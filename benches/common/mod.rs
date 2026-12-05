//! Synthetic corpora for the benchmarks, built from the fictional notes in
//! `bench/example/notes` (never from anyone's real memory) in a temporary directory that
//! is removed when the corpus is dropped.

#![allow(dead_code)] // each bench target uses part of this module

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Notes per directory: about what a Claude Code project memory dir holds, so a corpus has
/// as many directories to list as a real one of the same size.
const NOTES_PER_DIR: usize = 20;

/// A directory tree of generated files; deleted on drop.
pub struct Corpus {
    pub root: PathBuf,
    /// `(directory, label)` pairs, as `Index::new` and `Transcripts::refresh` take them.
    pub dirs: Vec<(PathBuf, String)>,
    /// Total bytes written.
    pub bytes: u64,
}

impl Drop for Corpus {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn fresh_root(kind: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let root = std::env::temp_dir().join(format!(
        "memdex-bench-{kind}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create bench temp dir");
    root
}

/// The example notes as `(name, body without frontmatter)`.
fn example_notes() -> Vec<(String, String)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/example/notes");
    let mut notes: Vec<(String, String)> = fs::read_dir(&dir)
        .expect("bench/example/notes")
        .flatten()
        .map(|e| {
            let name = e.path().file_stem().unwrap().to_string_lossy().into_owned();
            let text = fs::read_to_string(e.path()).unwrap();
            let body = match text.strip_prefix("---\n").and_then(|r| r.split_once("\n---")) {
                Some((_, rest)) => rest.trim().to_string(),
                None => text.trim().to_string(),
            };
            (name, body)
        })
        .collect();
    notes.sort();
    notes
}

/// The text of one synthetic note: every example note as a section (~1.7 KB, about the size
/// of a real memory note) plus a line with identifiers unique to note `i`.
pub fn note_text(i: usize) -> String {
    let mut s =
        format!("---\nname: note-{i}\ndescription: Team notes, copy {i}\nkeywords: build cache, ci, releases\n---\n\n");
    for (name, body) in example_notes() {
        s.push_str(&format!("# {name}\n{body}\n\n"));
    }
    s.push_str(&format!(
        "# Service {i}\n- svc-{i} runs on host{i}.example.net port {} (owner team-{})\n",
        10_000 + i,
        i % 17
    ));
    s
}

/// `n` notes spread over directories of `NOTES_PER_DIR`.
pub fn notes(n: usize) -> Corpus {
    let root = fresh_root("notes");
    let mut dirs = Vec::new();
    let mut bytes = 0;
    for i in 0..n {
        if i % NOTES_PER_DIR == 0 {
            let d = root.join(format!("project-{}", i / NOTES_PER_DIR));
            fs::create_dir_all(&d).unwrap();
            dirs.push((d, format!("project-{}", i / NOTES_PER_DIR)));
        }
        let text = note_text(i);
        bytes += text.len() as u64;
        fs::write(dirs.last().unwrap().0.join(format!("note-{i}.md")), text).unwrap();
    }
    Corpus { root, dirs, bytes }
}

fn json_line(v: serde_json::Value) -> String {
    let mut s = v.to_string();
    s.push('\n');
    s
}

/// `files` Claude Code session transcripts of `exchanges` exchanges each, in 4 project
/// dirs. Like real ones, they are mostly tool output: each exchange is a prompt, a tool
/// call, `noise` bytes of tool result and a text reply, so the conversation is a few % of
/// the bytes.
pub fn transcripts(files: usize, exchanges: usize, noise: usize) -> Corpus {
    let root = fresh_root("hist");
    let dirs: Vec<(PathBuf, String)> = (0..4)
        .map(|p| {
            let d = root.join(format!("-home-user-projects-p{p}"));
            fs::create_dir_all(&d).unwrap();
            (d, format!("projects-p{p}"))
        })
        .collect();
    let line = "line of build output with a path /srv/app/target/release/deps and a hash 9f3c2a1b\n";
    let filler = line.repeat(noise.div_ceil(line.len()));
    let mut bytes = 0;
    for f in 0..files {
        let mut s = String::new();
        for e in 0..exchanges {
            let ts = format!("2026-01-{:02}T10:{:02}:00Z", f % 28 + 1, e % 60);
            s.push_str(&json_line(serde_json::json!({
                "type": "user", "timestamp": ts,
                "message": {"role": "user", "content": format!("why is the build cache on host{f}.example.net slow after deploy {e}?")}
            })));
            s.push_str(&json_line(serde_json::json!({
                "type": "assistant",
                "message": {"role": "assistant", "content": [{"type": "tool_use", "name": "Bash", "input": {"command": "cargo build --release"}}]}
            })));
            s.push_str(&json_line(serde_json::json!({
                "type": "user",
                "message": {"role": "user", "content": [{"type": "tool_result", "content": &filler[..noise]}]}
            })));
            s.push_str(&json_line(serde_json::json!({
                "type": "assistant",
                "message": {"role": "assistant", "content": [{"type": "text", "text": format!(
                    "The cache key changed in deploy {e}: it is keyed on the lockfile hash, so every dependency bump \
                     rebuilds from scratch. Pin the toolchain and warm the cache on host{f}.example.net port {}.", 9000 + f
                )}]}
            })));
        }
        bytes += s.len() as u64;
        fs::write(dirs[f % dirs.len()].0.join(format!("session-{f:04}.jsonl")), s).unwrap();
    }
    Corpus { root, dirs, bytes }
}
