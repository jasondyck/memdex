//! memdex — fast, lightweight memory for AI agents: full-text search over
//! markdown memory notes plus a shared, agent-writable vault, served over MCP.
//!
//! Usage:
//!   memdex serve [OPTS]                         MCP over stdio (Claude Code, other MCP agents)
//!   memdex http --listen ADDR --client CONF...  MCP over HTTP for remote agents
//!   memdex search QUERY [OPTS] [--limit N]      search from the shell
//!   memdex read FILE [SECTION] [OPTS]           print a note (or matching parts)
//!   memdex remember TOPIC FACT [OPTS]           add a fact to the shared vault
//!   memdex update [--check] [--version vX.Y.Z]  update from GitHub releases (verified)
//!   memdex stats [--json]  (or --stats / --about)  what is indexed: notes, transcripts, version
//!
//! OPTS: --config FILE | --agent NAME | --dir DIR | --write-dir DIR | --read-only
//! Without --config: all ~/.claude/projects/*/memory dirs + ~/memory (writable).

mod http;
mod update;

use memdex::config::{self, Config};
use memdex::index::{self, Hit, Index, Source, Tuning, read_file};
use memdex::{doctor, embed, porter, remember, transcripts};
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Per-hit snippet budget (query-focused lines); the full section is one `read {id}` away.
/// 3 hits x 1200 chars delivered the answer in 81% of held-out questions vs 60% for 6 x 500,
/// at the same ~2.8k chars of output. Since 0.7.2 the top hit gets `TOP_SNIPPET_X` times
/// this: 2500 + 1000 + 1000 (with each note's description) delivers the answer in 77% of the
/// tuning questions vs 68% for 3 x 1200, for ~13% more output.
const SNIPPET_CHARS: usize = 1000;
/// The top hit's snippet budget, as a multiple of the others'.
const TOP_SNIPPET_X: f64 = 2.5;
/// Cap on the note description shown under a hit.
const ABOUT_CHARS: usize = 300;
const DEFAULT_LIMIT: u64 = 3;
/// Cap for whole-file reads, so one call can't flood the context.
const READ_CAP: usize = 24_000;

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        return s.to_string();
    }
    let cut: String = s.chars().take(n).collect();
    format!("{cut}…")
}

/// Appended when the top hit explains less than half of the query: the agent should
/// retry with other words rather than settle for a near-miss.
const WEAK_HINT: &str = "weak match: the top result covers less than half of the query's words — if this \
is not the answer, search again with other words (a synonym, the category, or the tool/service name).";

/// Render hits for an agent. With `query`, snippets come from `Index::snippet`
/// (query-focused lines); `full` returns whole sections.
pub fn format_hits_n(idx: &Index, hits: &[Hit], full: bool, snip: usize, query: Option<&str>) -> String {
    if hits.is_empty() {
        return "No matches. Try fewer or different key words (service, host, error text).".into();
    }
    let mut out = String::new();
    for (rank, h) in hits.iter().enumerate() {
        // The top hit is usually the answer's note: show more of it.
        let snip = if rank == 0 {
            (snip as f64 * TOP_SNIPPET_X) as usize
        } else {
            snip
        };
        let heading = if h.heading.is_empty() {
            String::new()
        } else {
            format!(" › {}", h.heading)
        };
        let updated = idx.updated(h).map(|d| format!(" (updated {d})")).unwrap_or_default();
        out.push_str(&format!("[{}] {}/{}{}{}\n", h.id, h.project, h.file, heading, updated));
        // The note's description often holds its gist (or the answer) while the hit is
        // another section; skip it when the note's summary is a result of its own.
        if let Some(sum) = idx.summary_of(h)
            && !hits
                .iter()
                .any(|o| o.file == h.file && o.project == h.project && o.heading == "(summary)")
        {
            let about = sum.split_once(": ").map_or(sum, |(_, d)| d).trim();
            if !about.is_empty() {
                out.push_str(&format!("about: {}\n", truncate(about, ABOUT_CHARS)));
            }
        }
        let body = match (full, query) {
            (true, _) => h.body.clone(),
            (false, Some(q)) => idx.snippet(&h.body, q, snip),
            (false, None) => truncate(&h.body, snip),
        };
        out.push_str(&body);
        out.push_str("\n\n");
    }
    if let Some(q) = query
        && idx.weak_match(q, hits)
    {
        out.push('\n');
        out.push_str(WEAK_HINT);
    }
    out.trim_end().to_string()
}

/// One agent's view: its index plus its config (identity, write access).
pub struct Server {
    pub index: Index,
    pub cfg: Config,
}

impl Server {
    fn instructions(&self) -> String {
        let mut s = String::from(
            "Long-term memory shared by the user's AI agents: notes on their setup (hosts, services, ports, IPs), \
             projects, past fixes, gotchas, decisions and preferences. Before answering or acting on anything \
             about their setup or projects, call `search` with the key nouns (service, host, error text, port); \
             use `read` for more. Results are past notes: verify live state (ports, paths, IPs) before acting.",
        );
        if self.index.hist.is_some() {
            s.push_str(
                " Past conversations (Claude Code session transcripts) are searchable too: pass `source: \"history\"` \
                 for \"what did we discuss/decide about X\" or when the notes don't settle it (`\"all\"` = both). \
                 Notes are curated; transcripts are raw and may be outdated.",
            );
        }
        if self.cfg.write_dir.is_some() {
            s.push_str(
                " When you learn something durable (a fix that worked and why, a gotcha, a decision, a changed \
                 host/port/service, a preference or correction), call `remember` with ONE self-contained fact, \
                 reusing an existing topic name from search results when one fits. Always pass `keywords`: 3-8 \
                 search aliases for that note — its category, synonyms, symptoms, and the words someone would \
                 ask with (\"ci cache, build cache, pipeline cache\" for a note about the CI cache), since the \
                 question rarely uses the note's own wording. Never store secrets (passwords, tokens, keys) — record where they live instead.",
            );
        }
        s
    }

    fn tool_defs(&self) -> Value {
        let mut tools = vec![
            json!({
                "name": "search",
                "description": "Search the memory notes. Returns the best-matching notes as `[id] project/file › heading` plus a one-line `about:` description of the note and the lines that match your query (up to 2500 chars for the top hit, 1000 for the others). Use key nouns: service, host, port, error text. Exact identifiers (IPs, hostnames) work too. A trailing `weak match:` line means the results explain little of your query: do not settle for them, search again with different words.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Key words, e.g. `ci cache key` or `203.0.113.7`"},
                        "limit": {"type": "integer", "description": "Max results (default 3, max 20)"},
                        "project": {"type": "string", "description": "Only notes whose project label contains this, e.g. `home`, `shared`, `projects-webshop`"},
                        "full": {"type": "boolean", "description": "Return whole sections instead of focused snippets"},
                        "source": {"type": "string", "enum": ["notes", "history", "all"], "description": "notes (default): curated memory notes; history: past conversations (session transcripts); all: both"}
                    },
                    "required": ["query"]
                }
            }),
            json!({
                "name": "read",
                "description": "Read memory: `id` from a search hit returns that whole section; `file` returns the whole note, optionally only the headings/paragraphs containing `section`.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "file": {"type": "string", "description": "Note name as search shows it, e.g. `release-checklist` or `home/release-checklist`"},
                        "section": {"type": "string", "description": "Word or heading text, e.g. `gotcha`"},
                        "project": {"type": "string", "description": "Disambiguate a note name that exists in several projects"}
                    }
                }
            }),
        ];
        tools.push(json!({
            "name": "stats",
            "description": "What memdex has indexed: notes per project, transcript files on disk vs indexed, exchanges, version. Use to answer whether something is covered.",
            "inputSchema": {"type": "object", "properties": {}}
        }));
        if self.cfg.write_dir.is_some() {
            tools.push(json!({
                "name": "remember",
                "description": "Save ONE durable fact to shared memory (visible to all agents). Appends a dated bullet to the topic's note (an existing note of that name anywhere, else one in the shared vault, created if new). Refuses anything that looks like a credential. Pass `keywords`: 3-8 search aliases (category, synonyms, symptoms, the words someone would ask with) — they are what makes the note findable when the question uses different vocabulary than the note.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Note name, e.g. `release-checklist` (no project prefix). Reuse an existing one from search when it fits."},
                        "fact": {"type": "string", "description": "Self-contained fact with context (host, path, date, why)."},
                        "description": {"type": "string", "description": "One-line summary; used only when the topic is new."},
                        "type": {"type": "string", "enum": ["user", "feedback", "project", "reference"], "description": "Default `project`."},
                        "keywords": {"type": "string", "description": "3-8 comma-separated search aliases for this note: category words, synonyms, symptoms, and how someone would phrase the question without using your wording (e.g. `ci cache, build cache, pipeline cache` for a note about the CI cache). Merged into the note's frontmatter and indexed with every section."}
                    },
                    "required": ["topic", "fact"]
                }
            }));
        }
        Value::Array(tools)
    }

    fn call_tool(&mut self, name: &str, args: &Value) -> Result<String, String> {
        let s = |k: &str| args.get(k).and_then(Value::as_str);
        match name {
            "search" => {
                let q = s("query").ok_or("`query` is required")?;
                let limit = args
                    .get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(DEFAULT_LIMIT)
                    .clamp(1, 20) as usize;
                let full = args.get("full").and_then(Value::as_bool).unwrap_or(false);
                let source = match s("source") {
                    None => Source::Notes,
                    Some(v) => Source::parse(v).ok_or("`source` must be notes, history or all")?,
                };
                if source != Source::Notes && self.index.hist.is_none() {
                    return Err("transcript search is not enabled for this agent".into());
                }
                let hits = self
                    .index
                    .search_in(q, limit, s("project"), source)
                    .map_err(|e| e.to_string())?;
                Ok(format_hits_n(&self.index, &hits, full, SNIPPET_CHARS, Some(q)))
            }
            "read" => {
                // Ids arrive as numbers, as strings, or copied with brackets (`"[42]"`).
                let id = args.get("id").and_then(|v| {
                    v.as_i64()
                        .or_else(|| v.as_str()?.trim().trim_matches(['[', ']']).parse().ok())
                });
                if let Some(id) = id {
                    return match self.index.chunk(id).map_err(|e| e.to_string())? {
                        Some(h) => Ok(format_hits_n(&self.index, &[h], true, 0, None)),
                        None => Err(format!(
                            "no section with id {id} (ids change when a note is edited; search again)"
                        )),
                    };
                }
                // Agents also send the note as `topic` (remember's word) or `query`.
                let file = s("file")
                    .or_else(|| s("topic"))
                    .or_else(|| s("query"))
                    .ok_or("pass `id` (from a search hit) or `file` (a note name, e.g. `release-checklist` or `home/release-checklist`)")?;
                self.index.refresh().map_err(|e| e.to_string())?;
                let path = self.index.find_file(file, s("project"))?;
                let text = read_file(&path, s("section"))?;
                Ok(if text.chars().count() > READ_CAP {
                    format!(
                        "{}\n\n[truncated at {READ_CAP} chars; pass `section` to read a part]",
                        truncate(&text, READ_CAP)
                    )
                } else {
                    text
                })
            }
            "stats" => Ok(stats_report(self, false)),
            "remember" => {
                let vault = self.cfg.write_dir.clone().ok_or("this agent is read-only")?;
                let asked = s("topic").ok_or("`topic` is required")?;
                self.index.refresh().map_err(|e| e.to_string())?;
                let topic = self.index.resolve_topic(asked);
                let into = self.index.note_outside_vault(&topic, &vault);
                let backups = config::backups_dir();
                let target = remember::Target {
                    vault: &vault,
                    into: into.as_deref(),
                    backups: &backups,
                };
                let fact = remember::Fact {
                    topic: &topic,
                    fact: s("fact").ok_or("`fact` is required")?,
                    description: s("description"),
                    kind: s("type"),
                    keywords: s("keywords"),
                };
                let mut msg = remember::remember_at(&target, &self.cfg.agent, &fact)?;
                // Make the new fact searchable immediately.
                self.index.refresh().map_err(|e| e.to_string())?;
                if remember::slugify(asked).as_deref() != Some(topic.as_str()) {
                    msg.push_str(&format!(" (topic `{asked}` resolved to the note `{topic}`)"));
                }
                if msg.starts_with("Created") {
                    let like = self.index.similar_names(&topic, 3);
                    if !like.is_empty() {
                        msg.push_str(&format!(
                            " Existing notes with similar names: {}. If one covers the same thing, pass its name as `topic` next time.",
                            like.join(", ")
                        ));
                    }
                }
                Ok(msg)
            }
            _ => Err(format!("unknown tool `{name}`")),
        }
    }

    /// One JSON-RPC message in, at most one response out (none for notifications).
    pub fn handle(&mut self, req: &Value) -> Option<Value> {
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(Value::Null);
        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": params.get("protocolVersion").cloned().unwrap_or(json!("2025-06-18")),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "memdex", "version": VERSION},
                "instructions": self.instructions()
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": self.tool_defs()})),
            "tools/call" => {
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or(json!({}));
                let (text, is_error) = match self.call_tool(name, &args) {
                    Ok(t) => (t, false),
                    Err(e) => (e, true),
                };
                Ok(json!({"content": [{"type": "text", "text": text}], "isError": is_error}))
            }
            _ => Err(json!({"code": -32601, "message": format!("method not found: {method}")})),
        };
        let id = id?;
        Some(match result {
            Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
            Err(e) => json!({"jsonrpc": "2.0", "id": id, "error": e}),
        })
    }
}

/// Resident memory of this process, where the OS exposes it cheaply.
fn rss_mb() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: f64 = s
        .lines()
        .find(|l| l.starts_with("VmRSS:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()?;
    Some(kb / 1024.0)
}

fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// `memdex stats` / the `stats` tool: what is indexed, so "is X covered?" has an answer.
fn stats_report(srv: &mut Server, json_out: bool) -> String {
    let t = Instant::now();
    let _ = srv.index.refresh();
    let notes_ms = t.elapsed().as_secs_f64() * 1e3;
    let exe = std::env::current_exe().ok();
    let install = exe.as_deref().map(update::install_kind).unwrap_or("unknown");
    let by_label = srv.index.notes_by_label();
    let dirs_with_notes = by_label.len();
    let hist = srv.index.history_stats();
    let rss = rss_mb();
    if json_out {
        let h = hist.as_ref().map(|(h, d)| {
            json!({"files_on_disk": h.on_disk, "files_read": h.read, "unreadable": h.unreadable,
                   "files_with_conversation": h.with_conversation, "exchanges": h.exchanges,
                   "bytes_scanned": h.bytes_scanned, "refresh_ms": d.as_secs_f64() * 1e3})
        });
        return json!({
            "version": VERSION,
            "binary": exe.map(|p| p.display().to_string()),
            "install": install,
            "agent": srv.cfg.agent,
            "write_dir": srv.cfg.write_dir.as_ref().map(|p| p.display().to_string()),
            "notes": {"notes": srv.index.file_count(), "sections": srv.index.section_count(),
                      "dirs": srv.index.dir_count(), "dirs_with_notes": dirs_with_notes,
                      "hidden_by_exclude": srv.index.hidden_count(), "refresh_ms": notes_ms,
                      "by_project": by_label.iter().map(|(l, n)| json!({"project": l, "notes": n})).collect::<Vec<_>>()},
            "transcripts": h,
            "embeddings": srv.index.model_name(),
            "rss_mb": rss,
        })
        .to_string();
    }
    let mut out = format!("memdex {VERSION} — {install}\n");
    if let Some(e) = &exe {
        out.push_str(&format!("  binary      {}\n", e.display()));
    }
    out.push_str(&format!(
        "  agent       {} · remember {}\n",
        srv.cfg.agent,
        srv.cfg
            .write_dir
            .as_ref()
            .map_or("off".into(), |p| format!("→ {}", p.display()))
    ));
    out.push_str(&format!(
        "  notes       {} notes ({} sections) in {} of {} dirs{}\n",
        srv.index.file_count(),
        srv.index.section_count(),
        dirs_with_notes,
        srv.index.dir_count(),
        match srv.index.hidden_count() {
            0 => String::new(),
            n => format!(" · {n} hidden by exclude"),
        }
    ));
    let top: Vec<String> = by_label.iter().take(8).map(|(l, n)| format!("{l} {n}")).collect();
    if !top.is_empty() {
        let more = by_label.len().saturating_sub(8);
        out.push_str(&format!(
            "              {}{}\n",
            top.join(" · "),
            if more > 0 {
                format!(" · +{more} more")
            } else {
                String::new()
            }
        ));
    }
    match &hist {
        Some((h, d)) => {
            out.push_str(&format!(
                "  transcripts {} files on disk · {} read{} · {} with conversation · {} exchanges\n",
                h.on_disk,
                h.read,
                if h.unreadable > 0 {
                    format!(" ({} unreadable)", h.unreadable)
                } else {
                    String::new()
                },
                h.with_conversation,
                thousands(h.exchanges as u64)
            ));
            out.push_str(&format!(
                "              {:.0} MB scanned · refreshed in {:.0} ms{}\n",
                h.bytes_scanned as f64 / 1e6,
                d.as_secs_f64() * 1e3,
                if h.on_disk == h.read {
                    " · all files indexed"
                } else {
                    ""
                }
            ));
        }
        None => out.push_str("  transcripts off (enable with the `transcripts` config directive or --transcripts)\n"),
    }
    out.push_str(&format!(
        "  embeddings  {}\n",
        srv.index.model_name().unwrap_or_else(|| "off".into())
    ));
    if let Some(r) = rss {
        out.push_str(&format!("  memory      {r:.0} MB RSS\n"));
    }
    out.trim_end().to_string()
}

fn serve_stdio(mut srv: Server) -> io::Result<()> {
    let stdin = io::stdin();
    let mut out = io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Value>(&line) {
            Ok(req) => srv.handle(&req),
            Err(e) => Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": e.to_string()}})),
        };
        if let Some(r) = resp {
            writeln!(out, "{r}")?;
            out.flush()?;
        }
    }
    Ok(())
}

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("memdex: {msg}");
    std::process::exit(1);
}

/// Pull `--flag VALUE` occurrences out of `args`.
fn take_all(args: &mut Vec<String>, flag: &str) -> Vec<String> {
    let mut out = Vec::new();
    while let Some(i) = args.iter().position(|a| a == flag) {
        args.remove(i);
        if i < args.len() {
            out.push(args.remove(i));
        } else {
            die(format!("{flag} needs a value"));
        }
    }
    out
}

fn take_flag(args: &mut Vec<String>, flag: &str) -> bool {
    let before = args.len();
    args.retain(|a| a != flag);
    args.len() != before
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if matches!(args.first().map(String::as_str), Some("--version" | "-V" | "version")) {
        println!("memdex {VERSION}");
        return;
    }
    update::cleanup_old_binary();
    if args.first().map(String::as_str) == Some("update") {
        // memdex update [--check] [--version vX.Y.Z]
        let check = args.iter().any(|a| a == "--check");
        let pinned = args
            .iter()
            .position(|a| a == "--version")
            .and_then(|i| args.get(i + 1).cloned());
        if let Err(e) = update::run(VERSION, check, pinned) {
            die(e);
        }
        return;
    }
    let configs = take_all(&mut args, "--config");
    let clients = take_all(&mut args, "--client");
    let dirs = take_all(&mut args, "--dir");
    let write_dirs = take_all(&mut args, "--write-dir");
    let agent = take_all(&mut args, "--agent").pop();
    let listen = take_all(&mut args, "--listen")
        .pop()
        .unwrap_or_else(|| "127.0.0.1:8765".into());
    let limit: usize = take_all(&mut args, "--limit")
        .pop()
        .and_then(|l| l.parse().ok())
        .unwrap_or(DEFAULT_LIMIT as usize);
    let read_only = take_flag(&mut args, "--read-only");
    let quiet = take_flag(&mut args, "--quiet");
    let no_model = take_flag(&mut args, "--no-model");
    let with_transcripts = take_flag(&mut args, "--transcripts");
    let no_transcripts = take_flag(&mut args, "--no-transcripts");
    let source = take_all(&mut args, "--source")
        .pop()
        .map(|v| Source::parse(&v).unwrap_or_else(|| die("--source must be notes, history or all")))
        .unwrap_or(Source::Notes);
    let model_arg = take_all(&mut args, "--model").pop();
    let snip: usize = take_all(&mut args, "--snip")
        .pop()
        .and_then(|l| l.parse().ok())
        .unwrap_or(SNIPPET_CHARS);
    let tune = match take_all(&mut args, "--tune").pop() {
        Some(t) => Tuning::parse(&t).unwrap_or_else(|e| die(e)),
        None => Tuning::default(),
    };
    let json_out = take_flag(&mut args, "--json");
    let fix = take_flag(&mut args, "--fix");
    let cmd = match args.first().map(String::as_str) {
        Some("--stats" | "--about" | "about") => "stats".to_string(),
        Some(c) => c.to_string(),
        None => "serve".into(),
    };

    if cmd == "http" {
        if clients.is_empty() {
            die("http needs at least one --client CONFIG (each with its own token)");
        }
        let cfgs: Vec<Config> = clients
            .iter()
            .map(|p| Config::load(&config::expand(p)).unwrap_or_else(|e| die(e)))
            .collect();
        http::run(&listen, cfgs).unwrap_or_else(|e| die(e));
        return;
    }

    let mut cfg = match configs.last() {
        Some(p) => Config::load(&config::expand(p)).unwrap_or_else(|e| die(e)),
        None if !dirs.is_empty() || !write_dirs.is_empty() => {
            let mut c = Config::parse("").unwrap();
            c.agent = "claude".into();
            c
        }
        None => Config::default_local(),
    };
    for d in dirs {
        cfg.add_dir(config::expand(&d), None);
    }
    if let Some(w) = write_dirs.last() {
        cfg.set_write_dir(config::expand(w));
    }
    if let Some(a) = agent {
        cfg.agent = a;
    }
    if read_only {
        cfg.write_dir = None;
    }

    let t0 = Instant::now();
    let model = if no_model {
        None
    } else {
        model_arg.as_deref().map(config::expand).or(cfg.model.clone())
    };
    let emb = model.map(|dir| Arc::new(embed::Embedder::load(&dir).unwrap_or_else(|e| die(format!("model: {e}")))));
    let transcripts_on = (cfg.transcripts || with_transcripts) && !no_transcripts;
    // A history search needs the transcripts read anyway, so start reading them before the
    // notes index is built (below) instead of after it. `serve` builds it on first use.
    let mut hist = transcripts_on.then(transcripts::Transcripts::default);
    let reading = if matches!(source, Source::History | Source::All) {
        hist.as_mut().map(|h| h.begin(&config::claude_project_dirs()))
    } else {
        None
    };
    let mut index = Index::with_model(cfg.dirs.clone(), cfg.exclude.clone(), tune, emb)
        .unwrap_or_else(|e| die(format!("index failed: {e}")));
    index.watch_claude = cfg.watch_claude;
    let built = t0.elapsed();
    if let (Some(h), Some(p)) = (hist.as_mut(), reading) {
        h.finish(p);
    }
    index.hist = hist;
    let mut srv = Server { index, cfg };
    match cmd.as_str() {
        "serve" => {
            eprintln!(
                "memdex {VERSION}: agent `{}`, {} notes indexed in {built:?}, write={}",
                srv.cfg.agent,
                srv.index.file_count(),
                srv.cfg.write_dir.is_some()
            );
            if let Err(e) = serve_stdio(srv) {
                die(e);
            }
        }
        "search" => {
            let q = args[1..].join(" ");
            let t = Instant::now();
            let hits = srv.index.search_in(&q, limit, None, source).unwrap_or_else(|e| die(e));
            println!("{}", format_hits_n(&srv.index, &hits, false, snip, Some(q.as_str())));
            eprintln!(
                "-- {} notes indexed in {built:?}; query took {:?}",
                srv.index.file_count(),
                t.elapsed()
            );
        }
        "read" => {
            let res = srv
                .index
                .find_file(args.get(1).map(String::as_str).unwrap_or(""), None)
                .and_then(|p| read_file(&p, args.get(2).map(String::as_str)));
            match res {
                Ok(t) => println!("{t}"),
                Err(e) => die(e),
            }
        }
        "remember" => {
            let (Some(topic), Some(fact)) = (args.get(1), args.get(2)) else {
                die("usage: memdex remember TOPIC FACT [--keywords a,b,c] [--type user|feedback|project|reference]");
            };
            let flag = |name: &str| {
                args.iter()
                    .position(|a| a == name)
                    .and_then(|i| args.get(i + 1))
                    .map(String::as_str)
            };
            let vault = srv
                .cfg
                .write_dir
                .clone()
                .unwrap_or_else(|| die("read-only: no write dir"));
            let topic = srv.index.resolve_topic(topic);
            let into = srv.index.note_outside_vault(&topic, &vault);
            let backups = config::backups_dir();
            let target = remember::Target {
                vault: &vault,
                into: into.as_deref(),
                backups: &backups,
            };
            let f = remember::Fact {
                topic: &topic,
                fact,
                description: None,
                kind: flag("--type"),
                keywords: flag("--keywords"),
            };
            match remember::remember_at(&target, &srv.cfg.agent, &f) {
                Ok(m) => println!("{m}"),
                Err(e) => die(e),
            }
        }
        "stems" => {
            // Debug: print the index's tokens for stdin text (used to check parity with SQLite FTS5).
            let mut text = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut text).ok();
            for t in porter::tokens(&text) {
                println!("{t}");
            }
        }
        "tokens" => {
            // Debug: token ids + first 5 vector values, to compare with Python model2vec.
            let dir = model_arg
                .as_deref()
                .map(config::expand)
                .or(config::default_model())
                .unwrap_or_else(|| die("no model"));
            let e = embed::Embedder::load(&dir).unwrap_or_else(|e| die(e));
            let t = args[1..].join(" ");
            let ids = e.token_ids(&t);
            println!(
                "RS {} {}",
                ids.len(),
                ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" ")
            );
            if let Some(v) = e.embed(&t) {
                println!(
                    "RSV {}",
                    v[..5].iter().map(|x| format!("{x:.5}")).collect::<Vec<_>>().join(" ")
                );
            }
        }
        "stats" => println!("{}", stats_report(&mut srv, json_out)),
        "doctor" => {
            let _ = srv.index.refresh();
            let notes: Vec<doctor::NoteFile> = srv
                .index
                .note_files()
                .into_iter()
                .map(|(path, label)| doctor::NoteFile { path, label })
                .collect();
            let mut findings = doctor::check(&notes, &remember::today());
            if fix {
                // Only mechanical repairs (repeated bullet dates, unquoted frontmatter values),
                // and only in the vault, where every write is a git commit.
                let fixable = |k: doctor::Kind| matches!(k, doctor::Kind::DoubleDate | doctor::Kind::BadFrontmatter);
                let vault = srv
                    .cfg
                    .write_dir
                    .clone()
                    .unwrap_or_else(|| die("--fix needs a vault (--write-dir)"));
                let mut files: Vec<PathBuf> = findings
                    .iter()
                    .filter(|f| fixable(f.kind) && f.path.parent() == Some(vault.as_path()))
                    .map(|f| f.path.clone())
                    .collect();
                files.sort();
                files.dedup();
                let outside = findings
                    .iter()
                    .filter(|f| fixable(f.kind) && f.path.parent() != Some(vault.as_path()))
                    .count();
                let n = remember::rewrite_lines(
                    &vault,
                    &files,
                    &srv.cfg.agent,
                    "doctor --fix: quote frontmatter values, drop repeated bullet dates",
                    &doctor::fix_text,
                )
                .unwrap_or_else(|e| die(e));
                eprintln!("fixed {n} lines in {} notes", files.len());
                if outside > 0 {
                    eprintln!("left {outside} outside the vault {} (not under git)", vault.display());
                }
                findings = doctor::check(&notes, &remember::today());
            }
            if json_out {
                let v: Vec<Value> = findings
                    .iter()
                    .map(|f| {
                        json!({"kind": f.kind.slug(), "note": f.note, "path": f.path.display().to_string(),
                               "line": f.line, "detail": f.detail})
                    })
                    .collect();
                println!("{}", json!({"notes": notes.len(), "findings": v}));
            } else {
                println!("{}", doctor::report(&findings, notes.len()));
            }
        }
        "bench" => bench(
            &mut srv,
            args.get(1).map(PathBuf::from),
            limit,
            snip,
            quiet,
            built,
            source,
        ),
        _ => die("usage: memdex [serve|http|search|read|remember|update|stats|doctor|bench] … (see source header)"),
    }
}

/// `memdex bench CASES.tsv`: accuracy + latency + output size over labelled queries.
/// Each line: `query<TAB>expected-note[,alt…][<TAB>answer substring]`.
/// "ans" = the answer substring appears in what the agent actually receives.
fn bench(
    srv: &mut Server,
    cases: Option<PathBuf>,
    limit: usize,
    snip: usize,
    quiet: bool,
    built: std::time::Duration,
    source: Source,
) {
    let path = cases.unwrap_or_else(|| die("usage: memdex bench CASES.tsv"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| die(e));
    let (mut n, mut top1, mut top3, mut topk, mut rr, mut bytes) = (0, 0, 0, 0, 0.0f64, 0usize);
    let (mut n_ans, mut ans) = (0, 0);
    let mut times = Vec::new();
    let mut misses = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 2 {
            continue;
        }
        let (q, want) = (cols[0], cols[1].split(',').map(str::trim).collect::<Vec<_>>());
        let t = Instant::now();
        let hits = srv.index.search_in(q, limit, None, source).unwrap_or_default();
        times.push(t.elapsed().as_secs_f64() * 1000.0);
        let shown = format_hits_n(&srv.index, &hits, false, snip, Some(q));
        bytes += shown.len();
        if let Some(a) = cols.get(2).filter(|a| !a.trim().is_empty()) {
            n_ans += 1;
            ans += shown.to_lowercase().contains(&a.trim().to_lowercase()) as usize;
        }
        let rank = hits.iter().position(|h| want.contains(&h.file.as_str()));
        n += 1;
        match rank {
            Some(r) => {
                rr += 1.0 / (r as f64 + 1.0);
                top1 += (r == 0) as usize;
                top3 += (r < 3) as usize;
                topk += 1;
            }
            None => misses.push(format!(
                "  MISS {q:?} want {want:?} got {:?}",
                hits.iter().take(3).map(|h| &h.file).collect::<Vec<_>>()
            )),
        }
    }
    if n == 0 {
        die("no cases");
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| times[((times.len() as f64 - 1.0) * p).round() as usize];
    let f = |k: usize| 100.0 * k as f64 / n as f64;
    let ans_s = if n_ans > 0 {
        format!(" | ans {:.1}%", 100.0 * ans as f64 / n_ans as f64)
    } else {
        String::new()
    };
    println!(
        "n {n} | top1 {:.1}% | top3 {:.1}% | top{limit} {:.1}% | MRR {:.3}{ans_s} | p50 {:.2}ms p95 {:.2}ms | out {} ch | build {:.0}ms",
        f(top1),
        f(top3),
        f(topk),
        rr / n as f64,
        pct(0.5),
        pct(0.95),
        bytes / n,
        built.as_secs_f64() * 1000.0
    );
    if !quiet {
        for m in misses {
            println!("{m}");
        }
    }
}
