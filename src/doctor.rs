//! `memdex doctor`: read-only health report on the notes. Each check names something that
//! measurably hurts recall or trust: notes whose answers search can't show whole, notes
//! missing the description every hit displays, notes that duplicate another under a
//! prefixed name, bullets that repeat their date, status lines that have likely gone stale,
//! `[[links]]` to notes that don't exist, and anything that looks like a credential.

use crate::index::split_frontmatter;
use crate::remember::{is_date, looks_secret};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};

/// Above this size a note is split into several pieces and search shows one at a time; on the
/// private bench such notes held a third of the answers the right note had but search left out.
pub const LARGE_NOTE_BYTES: usize = 10_000;
/// A status line ("not pushed yet", "pending") older than this is reported as possibly stale.
pub const STALE_DAYS: i64 = 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Secret,
    PrefixedDuplicate,
    LargeNote,
    NoDescription,
    DoubleDate,
    StaleStatus,
    BrokenLink,
    SameName,
}

impl Kind {
    pub fn slug(self) -> &'static str {
        match self {
            Kind::Secret => "secret",
            Kind::PrefixedDuplicate => "prefixed-duplicate",
            Kind::LargeNote => "large-note",
            Kind::NoDescription => "no-description",
            Kind::DoubleDate => "double-date",
            Kind::StaleStatus => "stale-status",
            Kind::BrokenLink => "broken-link",
            Kind::SameName => "same-name",
        }
    }

    /// What the finding costs and what to do about it, shown once per kind.
    pub fn advice(self) -> &'static str {
        match self {
            Kind::Secret => "looks like a credential: move it to a secret store and record where it lives instead",
            Kind::PrefixedDuplicate => {
                "named like a project-prefixed copy of an existing note (an agent passed `label-name` as the topic): merge it into that note"
            }
            Kind::LargeNote => {
                "search shows one ~3,000-char piece of a note this big at a time, so answers get cut off: split it into notes by topic"
            }
            Kind::NoDescription => {
                "no `description:` in the frontmatter, so hits from this note show no `about:` line and the note has no summary to match"
            }
            Kind::DoubleDate => "bullet repeats its own date at the start of the fact: drop the second copy",
            Kind::StaleStatus => {
                "status line older than 30 days: check whether it is still true and update or remove it"
            }
            Kind::BrokenLink => "`[[link]]` to a note that does not exist (renamed, deleted, or never written)",
            Kind::SameName => {
                "the same note name in more than one place: fine if they are different notes, otherwise merge"
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub kind: Kind,
    pub path: PathBuf,
    /// `label/stem`, as search results show the note.
    pub note: String,
    /// 1-based line in the file, when the finding is about one line.
    pub line: Option<usize>,
    pub detail: String,
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.line {
            Some(l) => write!(f, "{}:{l}  {}", self.note, self.detail),
            None => write!(f, "{}  {}", self.note, self.detail),
        }
    }
}

/// One note to check: its file and the label search shows for its directory.
pub struct NoteFile {
    pub path: PathBuf,
    pub label: String,
}

fn stem(p: &Path) -> String {
    p.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Days since 1970-01-01 of a `YYYY-MM-DD` date (days-from-civil, H. Hinnant).
fn day_number(d: &str) -> Option<i64> {
    if !is_date(d) {
        return None;
    }
    let (y, m, dd): (i64, i64, i64) = (d[..4].parse().ok()?, d[5..7].parse().ok()?, d[8..].parse().ok()?);
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + dd - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

/// `(date, rest after the bullet's own "(agent): " prefix)` of a dated bullet line.
fn dated_bullet(line: &str) -> Option<(&str, &str)> {
    let rest = line.trim_start();
    let rest = rest.strip_prefix("- ").or_else(|| rest.strip_prefix("* "))?;
    let date = rest.get(..10).filter(|d| is_date(d))?;
    let mut fact = rest[10..].trim_start();
    // `(agent):` as `remember` writes it, or a bare `:`.
    if let Some(r) = fact.strip_prefix('(').and_then(|r| r.split_once("):")) {
        fact = r.1;
    } else if let Some(r) = fact.strip_prefix(':') {
        fact = r;
    }
    Some((date, fact.trim_start()))
}

/// `line` without the second copy of its bullet's date, when the fact repeats it:
/// `- 2026-01-05 (bot): 2026-01-05: x` → `- 2026-01-05 (bot): x`. `None` when there is
/// nothing to drop (or dropping it would leave the bullet empty).
pub fn undouble_date(line: &str) -> Option<String> {
    let (date, fact) = dated_bullet(line)?;
    let rest = fact.strip_prefix(date)?;
    if !rest.starts_with([':', ',', ' ', '-', '—']) {
        return None;
    }
    let rest = rest.trim_start_matches([':', ',', ' ', '-', '—']);
    if rest.is_empty() {
        return None;
    }
    // `fact` is a suffix of `line`, so the bullet's prefix is everything before it.
    let start = line.len() - fact.len();
    Some(format!("{}{rest}", &line[..start]))
}

/// Phrases that describe a state expected to change soon.
const STATUS_PHRASES: &[&str] = &[
    "not pushed",
    "not merged",
    "not yet",
    "pending",
    "waiting on",
    "waiting for",
    "in progress",
    "wip",
    "todo",
    "to do:",
    "next step",
    "blocked on",
    "not deployed",
    "not released",
];

fn status_phrase(line: &str) -> Option<&'static str> {
    let low = line.to_lowercase();
    STATUS_PHRASES.iter().copied().find(|p| {
        low.match_indices(p).any(|(i, _)| {
            // Whole words only: `wip` must not match `wiped`.
            let before = low[..i].chars().next_back().is_none_or(|c| !c.is_alphanumeric());
            let after = low[i + p.len()..].chars().next().is_none_or(|c| !c.is_alphanumeric());
            before && after
        })
    })
}

/// `line` with the contents of its `inline code` spans removed.
fn without_inline_code(line: &str) -> String {
    line.split('`').step_by(2).collect::<Vec<_>>().join(" ")
}

fn clip(s: &str, n: usize) -> String {
    let s = s.trim();
    if s.chars().count() <= n {
        return s.to_string();
    }
    format!("{}…", s.chars().take(n).collect::<String>())
}

/// Check every note. `today` is `YYYY-MM-DD`. Findings come back ordered by kind, then note.
pub fn check(notes: &[NoteFile], today: &str) -> Vec<Finding> {
    let today_n = day_number(today).unwrap_or(0);
    let mut out = Vec::new();
    let stems: HashSet<String> = notes.iter().map(|n| stem(&n.path)).collect();
    let mut by_stem: HashMap<String, Vec<&NoteFile>> = HashMap::new();
    for n in notes {
        by_stem.entry(stem(&n.path)).or_default().push(n);
    }
    let labels: HashSet<&str> = notes.iter().map(|n| n.label.as_str()).collect();

    for n in notes {
        let Ok(text) = std::fs::read_to_string(&n.path) else {
            continue;
        };
        let s = stem(&n.path);
        let note = format!("{}/{s}", n.label);
        let finding = |kind, line, detail: String| Finding {
            kind,
            path: n.path.clone(),
            note: note.clone(),
            line,
            detail,
        };

        // Project-prefixed copies: `projects-foo` or `<label>-foo` next to an existing `foo`.
        let prefixed = labels
            .iter()
            .filter_map(|l| s.strip_prefix(&format!("{l}-")))
            .chain(s.strip_prefix("projects-"))
            .find(|rest| stems.contains(*rest));
        if let Some(rest) = prefixed {
            let target: Vec<String> = by_stem[rest].iter().map(|o| format!("{}/{rest}", o.label)).collect();
            out.push(finding(
                Kind::PrefixedDuplicate,
                None,
                format!("→ {}", target.join(", ")),
            ));
        }

        if text.len() > LARGE_NOTE_BYTES {
            out.push(finding(Kind::LargeNote, None, format!("{} KB", text.len() / 1000)));
        }

        let (meta, _) = split_frontmatter(&text);
        if meta.description.trim().is_empty() {
            out.push(finding(Kind::NoDescription, None, String::new()));
        }

        // The newest date seen so far stands in for undated lines below it.
        let mut newest: Option<&str> = None;
        let mut in_code = false;
        for (i, line) in text.lines().enumerate() {
            let lno = Some(i + 1);
            if line.trim_start().starts_with("```") {
                in_code = !in_code;
            }
            if let Some(why) = looks_secret(line) {
                out.push(finding(Kind::Secret, lno, format!("({why})")));
            }
            let bullet = dated_bullet(line);
            if let Some((date, _)) = bullet {
                if newest.is_none_or(|d| date > d) {
                    newest = Some(date);
                }
                if undouble_date(line).is_some() {
                    out.push(finding(Kind::DoubleDate, lno, clip(line, 70)));
                }
            }
            if !in_code && let Some(p) = status_phrase(line) {
                let date = bullet.map(|(d, _)| d).or(newest);
                if let Some(age) = date.and_then(day_number).map(|d| today_n - d)
                    && age > STALE_DAYS
                {
                    out.push(finding(
                        Kind::StaleStatus,
                        lno,
                        format!("“{p}”, {age} days old: {}", clip(line, 90)),
                    ));
                }
            }
            if !in_code {
                // `[[x]]` inside inline code is TOML or template syntax, not a link.
                let prose = without_inline_code(line);
                let mut rest = prose.as_str();
                while let Some(a) = rest.find("[[") {
                    let Some(b) = rest[a + 2..].find("]]") else { break };
                    let target = rest[a + 2..a + 2 + b].split(['|', '#']).next().unwrap_or("").trim();
                    let target = target.rsplit('/').next().unwrap_or(target).trim_end_matches(".md");
                    // A dotted target (`[[fleet.sites]]`) is a TOML table, not a note.
                    if !target.is_empty() && !target.contains('.') && !stems.contains(target) {
                        out.push(finding(Kind::BrokenLink, lno, format!("[[{target}]]")));
                    }
                    rest = &rest[a + 2 + b + 2..];
                }
            }
        }
    }

    let mut same: Vec<_> = by_stem.iter().filter(|(_, v)| v.len() > 1).collect();
    same.sort_by(|a, b| a.0.cmp(b.0));
    for (s, v) in same {
        let mut labels: Vec<&str> = v.iter().map(|n| n.label.as_str()).collect();
        labels.sort_unstable();
        out.push(Finding {
            kind: Kind::SameName,
            path: v[0].path.clone(),
            note: s.clone(),
            line: None,
            detail: format!("in {}", labels.join(", ")),
        });
    }

    out.sort_by(|a, b| (a.kind, &a.note, a.line).cmp(&(b.kind, &b.note, b.line)));
    out
}

/// Human-readable report: one block per kind with its advice, findings under it.
pub fn report(findings: &[Finding], notes: usize) -> String {
    if findings.is_empty() {
        return format!("{notes} notes checked: no problems found.");
    }
    let mut out = format!("{notes} notes checked, {} findings.\n", findings.len());
    let mut i = 0;
    while i < findings.len() {
        let kind = findings[i].kind;
        let n = findings[i..].iter().take_while(|f| f.kind == kind).count();
        out.push_str(&format!("\n{} ({n}): {}\n", kind.slug(), kind.advice()));
        for f in &findings[i..i + n] {
            out.push_str(&format!("  {f}\n"));
        }
        i += n;
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn vault(name: &str, files: &[(&str, &str, &str)]) -> (PathBuf, Vec<NoteFile>) {
        let root = std::env::temp_dir().join(format!("memdex-doctor-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let mut notes = Vec::new();
        for (label, stem, text) in files {
            let d = root.join(label);
            fs::create_dir_all(&d).unwrap();
            let p = d.join(format!("{stem}.md"));
            fs::write(&p, text).unwrap();
            notes.push(NoteFile {
                path: p,
                label: label.to_string(),
            });
        }
        (root, notes)
    }

    fn kinds(f: &[Finding]) -> Vec<(Kind, String, Option<usize>)> {
        f.iter().map(|f| (f.kind, f.note.clone(), f.line)).collect()
    }

    #[test]
    fn finds_each_problem_once() {
        let fm = "---\nname: x\ndescription: a note\n---\n";
        let (root, notes) = vault(
            "all",
            &[
                (
                    "shared",
                    "build-cache",
                    &format!("{fm}- 2026-01-05 (bot): 2026-01-05: keyed on lockfile\n"),
                ),
                ("shared", "shared-build-cache", &format!("{fm}more about the cache\n")),
                ("home", "big", &format!("{fm}{}", "line of text\n".repeat(1000))),
                ("home", "bare", "no frontmatter at all\n"),
                (
                    "home",
                    "status",
                    &format!(
                        "{fm}- 2026-01-02 (bot): fix NOT pushed yet\n- 2026-03-01 (bot): wiped the cache\n\
                         - 2026-03-01 (bot): pending review\nsee [[build-cache]] and [[gone-note]], not `[[toml.table]]`\n"
                    ),
                ),
                (
                    "home",
                    "creds",
                    &format!("{fm}api_key=abcdef123456\n```\n[[not-a-link]] todo\n```\n"),
                ),
                ("projects-x", "build-cache", &format!("{fm}another copy\n")),
            ],
        );
        let f = check(&notes, "2026-03-10");
        let _ = fs::remove_dir_all(&root);
        assert_eq!(
            kinds(&f),
            vec![
                (Kind::Secret, "home/creds".into(), Some(5)),
                (Kind::PrefixedDuplicate, "shared/shared-build-cache".into(), None),
                (Kind::LargeNote, "home/big".into(), None),
                (Kind::NoDescription, "home/bare".into(), None),
                (Kind::DoubleDate, "shared/build-cache".into(), Some(5)),
                // "not pushed" on 01-02 is 67 days old; "pending" on 03-01 is 9 days old and
                // `wiped` is not `wip`.
                (Kind::StaleStatus, "home/status".into(), Some(5)),
                (Kind::BrokenLink, "home/status".into(), Some(8)),
                (Kind::SameName, "build-cache".into(), None),
            ],
            "{f:#?}"
        );
        // The secret's value is never echoed.
        assert!(!report(&f, notes.len()).contains("abcdef123456"));
    }

    #[test]
    fn undouble_dates() {
        let fix = |l: &str| undouble_date(l);
        assert_eq!(
            fix("- 2026-01-05 (bot): 2026-01-05: keyed").as_deref(),
            Some("- 2026-01-05 (bot): keyed")
        );
        assert_eq!(
            fix("- 2026-01-05 (bot): 2026-01-05 decision: x").as_deref(),
            Some("- 2026-01-05 (bot): decision: x")
        );
        assert_eq!(
            fix("  * 2026-01-05: 2026-01-05 — x").as_deref(),
            Some("  * 2026-01-05: x")
        );
        // A different date is kept: it may be when the thing happened.
        assert_eq!(fix("- 2026-01-05 (bot): 2026-01-04: x"), None);
        assert_eq!(fix("- 2026-01-05 (bot): 2026-01-05"), None);
        assert_eq!(fix("- 2026-01-05 (bot): 2026-01-05x"), None);
        assert_eq!(fix("plain line"), None);
    }

    #[test]
    fn day_numbers() {
        assert_eq!(day_number("1970-01-01"), Some(0));
        assert_eq!(
            day_number("2026-03-10").unwrap() - day_number("2026-01-02").unwrap(),
            67
        );
        assert_eq!(day_number("2024-03-01").unwrap() - day_number("2024-02-28").unwrap(), 2);
        assert_eq!(day_number("not a date"), None);
    }
}
