//! Claude Code session transcripts (`~/.claude/projects/<project>/<session>.jsonl`) as a
//! second, separate index ("history"), so curated notes keep their own ranking.
//!
//! Only the conversation is indexed — the user's prompts and Claude's text replies,
//! about 3% of a typical transcript. Tool calls, tool results (file dumps, command
//! output), thinking, sidechains and injected system text are skipped. Each prompt plus
//! the replies to it becomes one section ("exchange").
//!
//! Transcripts are append-only and can be hundreds of MB, so each file is read
//! incrementally from the last offset; only the still-open last exchange is re-indexed.

use crate::fts::{Doc, Fts, Phrase, Section};
use memchr::memmem;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

/// Transcript ids live above this so they never collide with note ids.
pub const ID_BASE: i64 = 1 << 40;
/// Long exchanges are capped (the start of the reply carries most of the signal).
const MAX_EXCHANGE: usize = 24_000;
/// Read buffer per scanner thread (the default 8 KiB is too small for megabytes of lines).
const READ_BUF: usize = 64 << 10;
/// Cap on scanner threads, and the memory/speed knob: each scanner holds the biggest line it
/// saw (a transcript can have multi-megabyte tool-result lines), about 2 MB of peak RSS each.
/// Cold build of ~580 MB of transcripts, notes index included, median of 6 interleaved runs:
/// 2 scanners 180 ms / 22.2 MB, 3 -> 132 ms / 24.5 MB, 4 -> 110 ms / 26.9 MB,
/// 6 -> 94 ms / 30.2 MB. Three keeps most of the speed at ~24 MB.
const MAX_THREADS: usize = 3;
/// Below this much new data the thread setup costs more than it saves (incremental refreshes).
const PARALLEL_MIN_BYTES: u64 = 2 << 20;
/// Injected, non-conversational blocks Claude Code wraps in tags.
const DROP_TAGS: &[&str] = &[
    "system-reminder",
    "local-command-stdout",
    "local-command-stderr",
    "local-command-caveat",
    "command-message",
    "command-name",
    "bash-stdout",
    "bash-stderr",
    "task-notification",
];

#[derive(Default, Clone)]
struct Exchange {
    when: String,
    prompt: String,
    reply: String,
}

#[derive(Default)]
struct FileState {
    offset: u64,
    mtime: Option<SystemTime>,
    /// The exchange still being written to, and its id in the index.
    open: Option<(Exchange, i64)>,
}

/// One file to (re-)read: everything the scan needs, so scanning needs no `&mut self`.
struct Job {
    path: PathBuf,
    /// Index key: the file path, as the `by_path` group.
    key: String,
    /// Section file name (`session-<id>`).
    file: String,
    label: String,
    offset: u64,
    mtime: Option<SystemTime>,
    /// The still-open last exchange carried over from the previous scan.
    open: Option<(Exchange, i64)>,
    /// Bytes still to read, for scheduling and for deciding whether to go parallel.
    bytes: u64,
}

/// What scanning one file found: the conversation, still unindexed.
struct Scan {
    /// Could not be opened (permissions, races with deletion): remember it as unreadable.
    unreadable: bool,
    /// Opened but could not seek to the last offset: leave the file's state (and the
    /// carried-over exchange) untouched so the next refresh tries again.
    stale: bool,
    consumed: u64,
    /// Exchanges finished inside this scan, best first (the order they ended).
    finished: Vec<Ready>,
    /// Index ids of exchanges replaced during the scan (their text now lives in `finished`
    /// or in the new `open`). Removed before the new sections are inserted.
    closed: Vec<i64>,
    open: Option<Open>,
}

/// One exchange ready to index: the section text plus its analyzed terms, both built on
/// the scan thread so the main thread only has to intern and post them.
struct Ready {
    heading: String,
    body: String,
    section: Section,
}

/// The exchange a file is still writing to.
struct Open {
    ready: Ready,
    /// The raw exchange, kept (and extended) by the next scan.
    x: Exchange,
    /// The id it had in the index before this scan (0 if it was never inserted).
    old: i64,
}

#[derive(Default)]
pub struct Transcripts {
    fts: Fts,
    files: HashMap<PathBuf, FileState>,
    /// `.claude/projects/<dir>` → project label (same labels as the memory notes).
    labels: HashMap<PathBuf, String>,
    /// Transcript files seen on disk at the last refresh.
    on_disk: usize,
    /// Files that couldn't be opened (permissions, races with deletion).
    unreadable: std::collections::HashSet<PathBuf>,
}

/// One scanned file, waiting for the indexing thread to take it (in directory order).
/// `Err` carries a scanner's panic payload, re-raised at that file's turn.
type Slot = Option<Result<Scan, Box<dyn std::any::Any + Send>>>;

/// A scan started by `Transcripts::begin` and consumed by `Transcripts::finish`.
pub struct Pending {
    jobs: Arc<Vec<Job>>,
    /// `None` when the read is small enough to do on the calling thread in `finish`.
    scan: Option<Readers>,
}

/// Scanner threads and the slots they fill, shared with the indexing thread.
struct Readers {
    slots: Arc<Mutex<Vec<Slot>>>,
    ready: Arc<std::sync::Condvar>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

/// What the history index holds, for `memdex stats`.
pub struct HistStats {
    pub on_disk: usize,
    pub read: usize,
    pub unreadable: usize,
    pub with_conversation: usize,
    pub exchanges: usize,
    pub bytes_scanned: u64,
}

fn strip_tags(text: &str) -> String {
    let mut out = text.to_string();
    for tag in DROP_TAGS {
        let (open, close) = (format!("<{tag}"), format!("</{tag}>"));
        while let Some(a) = out.find(&open) {
            match out[a..].find(&close) {
                Some(b) => out.replace_range(a..a + b + close.len(), ""),
                None => {
                    out.truncate(a);
                    break;
                }
            }
        }
    }
    // Pasted text is the user's input: keep it, drop just the wrapper tags.
    while let Some(a) = out.find("<pasted_content") {
        match out[a..].find('>') {
            Some(b) => out.replace_range(a..a + b + 1, ""),
            None => break,
        }
    }
    out.replace("</pasted_content>", "").trim().to_string()
}

/// The user's own words in a transcript line, if it is a real prompt.
fn prompt_text(e: &Value) -> Option<String> {
    if e["type"] != "user" || e["isMeta"] == true || e["isSidechain"] == true {
        return None;
    }
    let text = match &e["message"]["content"] {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter(|b| b["type"] == "text")
            .filter_map(|b| b["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => return None,
    };
    let text = strip_tags(&text);
    (!text.is_empty() && !text.starts_with("[Request interrupted")).then_some(text)
}

fn reply_text(e: &Value) -> Option<String> {
    if e["type"] != "assistant" || e["isSidechain"] == true {
        return None;
    }
    let text: Vec<&str> = e["message"]["content"]
        .as_array()?
        .iter()
        .filter(|b| b["type"] == "text")
        .filter_map(|b| b["text"].as_str())
        .collect();
    (!text.is_empty()).then(|| text.join("\n"))
}

/// The pre-filter needles, as SIMD finders: every line of every transcript is searched
/// for all of them, and `str::contains` scans byte by byte.
struct Needles {
    tool_result: memmem::Finder<'static>,
    tool_use: memmem::Finder<'static>,
    text: memmem::Finder<'static>,
    user: memmem::Finder<'static>,
    assistant: memmem::Finder<'static>,
    ty: memmem::Finder<'static>,
}

fn needles() -> &'static Needles {
    static NEEDLES: OnceLock<Needles> = OnceLock::new();
    NEEDLES.get_or_init(|| {
        let f = |s: &str| memmem::Finder::new(s.as_bytes()).into_owned();
        Needles {
            tool_result: f("\"tool_result\""),
            tool_use: f("\"tool_use\""),
            text: f("\"text\""),
            user: f("\"user\""),
            assistant: f("\"assistant\""),
            ty: f("\"type\""),
        }
    })
}

/// True if the line has a `"type": "user"` / `"type": "assistant"` member (any JSON
/// spacing). Deliberately a superset test: a nested `type` also counts, since a false
/// positive only costs a parse while a false negative would drop conversation text.
fn has_conv_type(line: &str) -> bool {
    let finder = &needles().ty;
    let hay = line.as_bytes();
    let mut from = 0;
    while let Some(i) = finder.find(&hay[from..]) {
        let at = from + i;
        if let Some(rest) = line[at + 6..].trim_start().strip_prefix(':') {
            let rest = rest.trim_start();
            if rest.starts_with("\"user\"") || rest.starts_with("\"assistant\"") {
                return true;
            }
        }
        from = at + 6;
    }
    false
}

/// Cheap pre-filter: most bytes are tool output (file dumps, command logs) that never
/// needs a JSON parse. Only skips lines that are clearly tool traffic, independent of
/// JSON formatting; anything else is parsed and checked properly.
fn may_matter(line: &str) -> bool {
    let n = needles();
    let hay = line.as_bytes();
    let has = |f: &memmem::Finder<'_>| f.find(hay).is_some();
    if has(&n.tool_result) {
        return false; // tool output is never a prompt or a reply
    }
    if has(&n.tool_use) && !has(&n.text) {
        return false; // a tool call with no text block
    }
    if !(has(&n.user) || has(&n.assistant)) {
        return false;
    }
    // Only `type: user|assistant` lines carry a prompt or a reply. `attachment`,
    // `api-request-blob` and friends can contain megabytes that merely mention them.
    has_conv_type(line)
}

/// Turn one exchange into the section text and its analyzed terms. Pure and
/// allocation-bound, so it runs on the scan thread instead of the indexing one.
fn prepare(file: &str, x: &Exchange) -> Ready {
    let prompt: String = x.prompt.chars().take(70).collect();
    let heading = format!("{} · {}", x.when, prompt.replace('\n', " "));
    let mut body = format!("User: {}\n\nClaude: {}", x.prompt, x.reply);
    if body.len() > MAX_EXCHANGE {
        let cut = (0..=MAX_EXCHANGE)
            .rev()
            .find(|i| body.is_char_boundary(*i))
            .unwrap_or(0);
        body.truncate(cut);
        body.push('…');
    }
    let section = Section::analyze(file, &heading, "", &body);
    Ready { heading, body, section }
}

/// Read one transcript from its last offset and pull out the conversation. Pure: it
/// touches no index, so files can be scanned in parallel and indexed in a fixed order.
fn scan(job: &Job, line: &mut String) -> Scan {
    let mut out = Scan {
        unreadable: true,
        stale: false,
        consumed: 0,
        finished: Vec::new(),
        closed: Vec::new(),
        open: None,
    };
    let mut open = job.open.clone();
    let Ok(mut f) = File::open(&job.path) else { return out };
    out.unreadable = false;
    if f.seek(SeekFrom::Start(job.offset)).is_err() {
        out.stale = true;
        return out;
    }
    let mut reader = BufReader::with_capacity(READ_BUF, f);
    line.clear();
    loop {
        line.clear();
        let Ok(n) = reader.read_line(line) else { break };
        if n == 0 || !line.ends_with('\n') {
            break; // EOF, or a line still being written: re-read it next time
        }
        out.consumed += n as u64;
        if !may_matter(line) {
            continue;
        }
        let Ok(e) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if let Some(p) = prompt_text(&e) {
            if let Some((x, id)) = open.take() {
                out.closed.push(id);
                out.finished.push(prepare(&job.file, &x));
            }
            let when = e["timestamp"].as_str().unwrap_or("").chars().take(10).collect();
            open = Some((
                Exchange {
                    when,
                    prompt: p,
                    reply: String::new(),
                },
                0,
            ));
        } else if let Some(r) = reply_text(&e)
            && let Some((x, _)) = open.as_mut()
        {
            if !x.reply.is_empty() {
                x.reply.push('\n');
            }
            x.reply.push_str(&r);
        }
    }
    if let Some((x, old)) = open {
        let ready = prepare(&job.file, &x);
        out.open = Some(Open { ready, x, old });
    }
    out
}

impl Transcripts {
    /// Pick up new / grown / removed transcripts under `roots` (each a `.claude/projects/<dir>`).
    pub fn refresh(&mut self, roots: &[(PathBuf, String)]) {
        let pending = self.begin(roots);
        self.finish(pending);
    }

    /// Start reading the pending transcripts on background threads and return without
    /// waiting for them (see `finish`), so the caller can do other work meanwhile — the
    /// notes index is built while the transcripts are being read.
    pub fn begin(&mut self, roots: &[(PathBuf, String)]) -> Pending {
        let jobs = self.plan(roots);
        let bytes: u64 = jobs.iter().map(|j| j.bytes).sum();
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(MAX_THREADS)
            .min(jobs.len());
        if threads < 2 || bytes < PARALLEL_MIN_BYTES {
            return Pending {
                jobs: Arc::new(jobs),
                scan: None,
            };
        }
        // Claim files in small windows, biggest first inside a window: the indexing thread
        // can only take file i after it has been scanned, so scanning too far ahead of it
        // (or starting the one huge transcript last) just makes it wait.
        let window = threads * 2;
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        for w in order.chunks_mut(window) {
            w.sort_by_key(|&i| std::cmp::Reverse(jobs[i].bytes));
        }
        let cursor = Arc::new(AtomicUsize::new(0));
        let ready = Arc::new(std::sync::Condvar::new());
        let slots: Arc<Mutex<Vec<Slot>>> = Arc::new(Mutex::new(jobs.iter().map(|_| None).collect()));
        let jobs = Arc::new(jobs);
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let (jobs, order, cursor, ready, slots) = (
                jobs.clone(),
                order.clone(),
                cursor.clone(),
                ready.clone(),
                slots.clone(),
            );
            handles.push(std::thread::spawn(move || {
                // One line buffer per scanner, reused for every file it reads: the biggest
                // line in a transcript can be megabytes.
                let mut line = String::new();
                loop {
                    let n = cursor.fetch_add(1, Ordering::Relaxed);
                    let Some(&i) = order.get(n) else { break };
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| scan(&jobs[i], &mut line)));
                    let mut g = slots.lock().unwrap();
                    g[i] = Some(r);
                    drop(g);
                    ready.notify_all();
                }
            }));
        }
        Pending {
            jobs,
            scan: Some(Readers { slots, ready, handles }),
        }
    }

    /// Wait for a `begin` scan and index what it read. Sections are inserted in directory
    /// order, so ids and ranking are the same as a sequential pass would give.
    pub fn finish(&mut self, pending: Pending) {
        let jobs = pending.jobs;
        let Some(Readers { slots, ready, handles }) = pending.scan else {
            // Too little to read to be worth threads: scan here.
            let mut line = String::new();
            for j in jobs.iter() {
                let s = scan(j, &mut line);
                self.apply(j, s);
            }
            self.fts.commit();
            return;
        };
        for i in 0..jobs.len() {
            let slot = {
                let mut g = slots.lock().unwrap();
                while g[i].is_none() {
                    g = ready.wait(g).unwrap();
                }
                g[i].take().unwrap()
            };
            match slot {
                Ok(s) => self.apply(&jobs[i], s),
                // Re-raise a scanner's panic at that file's turn.
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        drop(slots);
        for h in handles {
            // A scanner only panics inside `catch_unwind`, so this cannot fail.
            if h.join().is_err() {
                break;
            }
        }
        // Newly interned terms are only in prefix order after a commit.
        self.fts.commit();
    }

    /// Which files need (re-)reading. Also drops sections of removed or rewritten files,
    /// so the returned jobs can be scanned in any order and applied in this one.
    fn plan(&mut self, roots: &[(PathBuf, String)]) -> Vec<Job> {
        for (dir, label) in roots {
            self.labels.insert(dir.clone(), label.clone());
        }
        let mut present = Vec::new();
        for (dir, _) in roots {
            let Ok(rd) = std::fs::read_dir(dir) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "jsonl") {
                    present.push((p, e.metadata().ok()));
                }
            }
        }
        self.on_disk = present.len();
        let keep: std::collections::HashSet<&PathBuf> = present.iter().map(|(p, _)| p).collect();
        let gone: Vec<PathBuf> = self.files.keys().filter(|p| !keep.contains(p)).cloned().collect();
        for p in gone {
            self.fts.remove_path(&p.to_string_lossy());
            self.files.remove(&p);
        }
        let mut jobs = Vec::new();
        for (p, meta) in present {
            let (len, mtime) = meta.map(|m| (m.len(), m.modified().ok())).unwrap_or((0, None));
            let st = self.files.entry(p.clone()).or_default();
            if st.mtime == mtime && st.offset == len {
                continue;
            }
            if len < st.offset {
                // Rewritten or truncated: start over for this file.
                self.fts.remove_path(&p.to_string_lossy());
                *st = FileState::default();
            }
            let label = p.parent().and_then(|d| self.labels.get(d)).cloned().unwrap_or_default();
            let session = p
                .file_stem()
                .map(|s| s.to_string_lossy().chars().take(8).collect::<String>())
                .unwrap_or_default();
            jobs.push(Job {
                key: p.to_string_lossy().into_owned(),
                file: format!("session-{session}"),
                label,
                offset: st.offset,
                mtime,
                open: st.open.take(),
                bytes: len.saturating_sub(st.offset),
                path: p,
            });
        }
        jobs
    }

    /// Index one scanned file. Ids are removed before the new sections are inserted, so
    /// the sections of a file keep the same slots a sequential pass would assign.
    fn apply(&mut self, job: &Job, s: Scan) {
        let Scan {
            unreadable,
            stale,
            consumed,
            finished,
            closed,
            open,
        } = s;
        if unreadable {
            self.unreadable.insert(job.path.clone());
        }
        if unreadable || stale {
            // Nothing was read: keep the carried-over exchange for the next refresh.
            let st = self.files.get_mut(&job.path).expect("state exists");
            st.open = job.open.clone();
            return;
        }
        self.unreadable.remove(&job.path);
        for id in &closed {
            self.fts.remove_id(*id);
        }
        // Consumed one by one, so each section's text and analyzed tokens are freed as soon
        // as it is indexed instead of at the end of the file.
        for r in finished {
            self.fts
                .insert_section(&job.key, &job.label, &job.file, &r.heading, &r.body, &r.section);
        }
        let mut open = open;
        if let Some(Open { ready, x, old }) = open {
            if old != 0 {
                self.fts.remove_id(old);
            }
            let id = self.fts.insert_section(
                &job.key,
                &job.label,
                &job.file,
                &ready.heading,
                &ready.body,
                &ready.section,
            );
            open = Some(Open { ready, x, old: id });
        }
        let st = self.files.get_mut(&job.path).expect("state exists");
        st.offset += consumed;
        st.mtime = job.mtime;
        st.open = open.map(|o| (o.x, o.old));
    }

    pub fn search(&self, phrases: &[Phrase], w: [f64; 4], project: Option<&str>, limit: usize) -> Vec<i64> {
        self.fts
            .search(phrases, w, project, limit)
            .into_iter()
            .map(|id| id + ID_BASE)
            .collect()
    }

    pub fn substring(&self, terms: &[String], project: Option<&str>, limit: usize) -> Vec<i64> {
        self.fts
            .substring(terms, project, limit)
            .into_iter()
            .map(|id| id + ID_BASE)
            .collect()
    }

    pub fn get(&self, id: i64) -> Option<&Doc> {
        self.fts.get(id - ID_BASE)
    }

    pub fn sessions(&self) -> usize {
        self.files.len()
    }

    pub fn stats(&self) -> HistStats {
        HistStats {
            on_disk: self.on_disk,
            read: self.files.len() - self.unreadable.len(),
            unreadable: self.unreadable.len(),
            with_conversation: self.fts.path_count(),
            exchanges: self.fts.len(),
            bytes_scanned: self.files.values().map(|s| s.offset).sum(),
        }
    }

    pub fn exchanges(&self) -> usize {
        self.fts.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn line(v: serde_json::Value) -> String {
        format!("{v}\n")
    }

    #[test]
    fn indexes_conversation_incrementally() {
        let root = std::env::temp_dir().join(format!("memdex-tx-{}", std::process::id()));
        let proj = root.join("-x-proj");
        std::fs::create_dir_all(&proj).unwrap();
        let path = proj.join("abcdef12-0000.jsonl");
        let mut f = File::create(&path).unwrap();
        let ts = "2026-01-02T03:04:05Z";
        // Pretty JSON (spaces after colons) must work too: the filter can't rely on compact output.
        f.write_all(format!("{}\n", serde_json::to_string_pretty(&serde_json::json!({"type":"user","timestamp":ts,"message":{"role":"user","content":"pretty formatted prompt about yaks"}})).unwrap().replace('\n', " ")).as_bytes()).unwrap();
        f.write_all(line(serde_json::json!({"type":"user","timestamp":ts,"message":{"role":"user","content":"how do I rotate the staging db password?"}})).as_bytes()).unwrap();
        f.write_all(line(serde_json::json!({"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","name":"Bash","input":{"command":"cat secrets"}}]}})).as_bytes()).unwrap();
        f.write_all(line(serde_json::json!({"type":"user","message":{"role":"user","content":[{"type":"tool_result","content":"zebra-tool-output"}]}})).as_bytes()).unwrap();
        f.write_all(line(serde_json::json!({"type":"user","isMeta":true,"message":{"role":"user","content":"<local-command-caveat>meta</local-command-caveat>"}})).as_bytes()).unwrap();
        f.write_all(line(serde_json::json!({"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Use the vault CLI, then restart the app."}]}})).as_bytes()).unwrap();
        drop(f);

        let roots = vec![(proj.clone(), "proj".to_string())];
        let mut t = Transcripts::default();
        t.refresh(&roots);
        let q = |t: &Transcripts, w: &str| {
            t.search(
                &[Phrase {
                    term: crate::porter::stem(w),
                    prefix: true,
                }],
                [4.0, 3.0, 1.0, 1.0],
                None,
                5,
            )
        };
        let hit = q(&t, "vault");
        assert_eq!(hit.len(), 1);
        let d = t.get(hit[0]).unwrap();
        assert_eq!((d.project.as_str(), d.file.as_str()), ("proj", "session-abcdef12"));
        assert!(d.heading.starts_with("2026-01-02 · how do I rotate"));
        assert_eq!(q(&t, "yaks").len(), 1, "pretty-printed JSON lines are indexed");
        assert!(q(&t, "zebra").is_empty(), "tool output must not be indexed");
        assert!(q(&t, "caveat").is_empty(), "meta lines must not be indexed");

        // Appending: the open exchange grows in place, a new prompt starts another.
        let mut f = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(line(serde_json::json!({"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Also update the kubernetes secret."}]}})).as_bytes()).unwrap();
        f.write_all(line(serde_json::json!({"type":"user","timestamp":ts,"message":{"role":"user","content":"thanks, what about the build cache?"}})).as_bytes()).unwrap();
        drop(f);
        t.refresh(&roots);
        assert_eq!(t.exchanges(), 3);
        let k = q(&t, "kubernetes");
        assert_eq!(k.len(), 1);
        assert!(
            t.get(k[0]).unwrap().body.contains("vault CLI"),
            "same exchange, extended"
        );
        assert_eq!(q(&t, "cache").len(), 1);
        drop(t);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn prefilters_non_conversation_lines() {
        // The top-level type decides; spacing after `:` and before the value is JSON-legal.
        assert!(has_conv_type(r#"{"type":"user","message":"x"}"#));
        assert!(has_conv_type(r#"{"type": "assistant", "message":"x"}"#));
        assert!(has_conv_type(r#"{"type" : "user"}"#));
        assert!(!has_conv_type(r#"{"type":"attachment","x":"the user said"}"#));
        assert!(!has_conv_type(
            r#"{"type":"api-request-blob","body":{"type":"system"}}"#
        ));
        assert!(!has_conv_type(r#"{"types":"user"}"#));
        assert!(!has_conv_type("no type member at all"));

        // A huge non-conversation line is skipped without being parsed.
        let big = serde_json::json!({
            "type": "api-request-blob",
            "body": {"messages": [{"role": "user", "content": "x".repeat(50_000)}]}
        });
        assert!(!may_matter(&format!("{big}\n")), "non-conversation types are skipped");
        assert!(may_matter(&line(
            serde_json::json!({"type":"user","message":{"content":"hi"}})
        )));
    }

    /// Several files big enough for the threaded path must produce exactly the ids and
    /// sections that reading them one at a time (in the same order) produces.
    #[test]
    fn parallel_scan_keeps_sequential_order() {
        let root = std::env::temp_dir().join(format!("memdex-tx-par-{}", std::process::id()));
        let par_dir = root.join("-x-par");
        std::fs::create_dir_all(&par_dir).unwrap();
        let par_roots = vec![(par_dir.clone(), "par".to_string())];
        let ts = "2026-01-02T03:04:05Z";
        // ~400 KB per file, so the whole refresh is well past PARALLEL_MIN_BYTES.
        let write_file = |dir: &std::path::Path, n: usize| {
            let path = dir.join(format!("abcdef0{n}-0000.jsonl"));
            let mut f = File::create(&path).unwrap();
            for i in 0..40 {
                f.write_all(
                    line(serde_json::json!({"type": "user", "timestamp": ts,
                    "message": {"role": "user", "content": format!("file{n} question {i} about widget")}}))
                    .as_bytes(),
                )
                .unwrap();
                f.write_all(
                    line(serde_json::json!({"type": "assistant", "message": {"role": "assistant",
                    "content": [{"type": "text", "text": format!("file{n} answer {i} {}", "padding ".repeat(150))}]}}))
                    .as_bytes(),
                )
                .unwrap();
            }
            path
        };

        // Parallel: everything appears at once, so all files are scanned concurrently.
        let mut paths = Vec::new();
        for n in 0..6 {
            paths.push(write_file(&par_dir, n));
        }
        let mut par = Transcripts::default();
        par.refresh(&par_roots);
        assert!(paths.iter().all(|p| par.files.contains_key(p)));

        // Sequential: the same directory, but scanned and indexed one job at a time.
        let mut seq = Transcripts::default();
        let jobs = seq.plan(&par_roots);
        assert_eq!(jobs.len(), 6);
        let mut line = String::new();
        for j in &jobs {
            let s = scan(j, &mut line);
            seq.apply(j, s);
        }
        assert_eq!(par.exchanges(), seq.exchanges());
        assert!(par.exchanges() >= 240, "every exchange is indexed once");
        for id in 1..=par.exchanges() as i64 {
            // `get` takes the public id, which lives above ID_BASE.
            let (a, b) = (par.get(ID_BASE + id).unwrap(), seq.get(ID_BASE + id).unwrap());
            assert_eq!(
                (a.project.as_str(), a.file.as_str(), a.heading.as_str(), a.body.as_str()),
                (b.project.as_str(), b.file.as_str(), b.heading.as_str(), b.body.as_str()),
                "id {id} differs between the parallel and the sequential pass"
            );
        }
        drop((par, seq));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn strips_injected_tags() {
        assert_eq!(
            strip_tags("hi <system-reminder>x\ny</system-reminder> there"),
            "hi  there"
        );
        assert_eq!(strip_tags("<command-name>/clear</command-name>"), "");
        assert_eq!(strip_tags("cut <system-reminder>never closed"), "cut");
        assert_eq!(
            strip_tags("<pasted_content id=\"x1\">log line</pasted_content> what broke?"),
            "log line what broke?"
        );
    }
}
