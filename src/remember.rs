//! `remember`: append a fact to a topic note in the shared vault.
//!
//! Notes are plain markdown with Claude-memory-style frontmatter, so any agent,
//! Obsidian, or a human can read and edit them. Each fact is one dated bullet
//! tagged with the agent that wrote it. Writes are serialised with a lock file,
//! written atomically, and committed to git when the vault is a repository.

use crate::index::{yaml_unquote, yaml_value};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::process::Command;

pub const MAX_FACT: usize = 2000;
const TYPES: &[&str] = &["user", "feedback", "project", "reference"];

/// Normalize a comma-separated keyword list: trimmed, deduped (case-insensitively), capped
/// at 12 words of 40 characters. `None` when nothing usable is left.
pub fn keywords_line(raw: &str) -> Option<String> {
    const MAX: usize = 12;
    const MAX_LEN: usize = 40;
    let mut out: Vec<String> = Vec::new();
    for k in raw.split(',') {
        let k = k.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut k: String = k.chars().take(MAX_LEN).collect();
        k = k.trim_matches(|c: char| c == '.' || c == ';' || c == '"').to_string();
        if k.is_empty() || out.iter().any(|x| x.eq_ignore_ascii_case(&k)) {
            continue;
        }
        out.push(k);
        if out.len() == MAX {
            break;
        }
    }
    (!out.is_empty()).then(|| out.join(", "))
}

/// Merge `new` keywords into a note's frontmatter `keywords:` line, adding the line (or a
/// minimal frontmatter block) when the note has none.
fn merge_keywords(text: &str, stem: &str, new: &str) -> String {
    let Some(rest) = text.strip_prefix("---\n") else {
        return match keywords_line(new) {
            Some(k) => format!("---\nname: {stem}\nkeywords: {}\n---\n\n{text}", yaml_value(&k)),
            None => text.to_string(),
        };
    };
    let Some(end) = rest.find("\n---") else {
        return text.to_string();
    };
    let fm = &rest[..end];
    let have = fm
        .lines()
        .find_map(|l| l.trim().strip_prefix("keywords:"))
        .map(yaml_unquote)
        .unwrap_or_default();
    let Some(merged) = keywords_line(&format!("{have},{new}")) else {
        return text.to_string();
    };
    let mut out = String::from("---\n");
    let mut done = false;
    for l in fm.lines() {
        if l.trim_start().starts_with("keywords:") {
            out.push_str(&format!("keywords: {}\n", yaml_value(&merged)));
            done = true;
        } else {
            out.push_str(l);
            out.push('\n');
        }
    }
    if !done {
        out.push_str(&format!("keywords: {}\n", yaml_value(&merged)));
    }
    out.push_str("---");
    out.push_str(&rest[end + 4..]);
    out
}

/// Topic name → note file stem: lowercase ASCII letters, digits and dashes.
pub fn slugify(topic: &str) -> Option<String> {
    let mut s = String::new();
    for c in topic.trim().chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c.to_ascii_lowercase());
        } else if !s.ends_with('-') && !s.is_empty() {
            s.push('-');
        }
    }
    let s = s.trim_end_matches('-').to_string();
    (!s.is_empty() && s.len() <= 64).then_some(s)
}

/// Why `text` looks like it contains a credential, if it does.
pub fn looks_secret(text: &str) -> Option<&'static str> {
    const PREFIXES: &[&str] = &[
        "sk-",
        "sk_live_",
        "ghp_",
        "gho_",
        "ghs_",
        "github_pat_",
        "glpat-",
        "tskey-",
        "xoxb-",
        "xoxp-",
        "AKIA",
        "hf_",
    ];
    if text.contains("-----BEGIN") {
        return Some("a PEM key block");
    }
    for word in text.split(|c: char| c.is_whitespace() || "\"'`()[]{}<>,;".contains(c)) {
        let w = word.trim_matches(|c: char| ".:".contains(c));
        // Known token formats.
        if PREFIXES.iter().any(|p| w.starts_with(p) && w.len() >= p.len() + 16) {
            return Some("a known API-token format");
        }
        // key=value / key: value pairs whose key names a credential.
        // Checks every `=`/`:` so `https://host/?token=…` is caught too.
        for (i, c) in w.char_indices() {
            if c != '=' && c != ':' {
                continue;
            }
            let k = w[..i]
                .rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let v = w[i + 1..].split('&').next().unwrap_or("");
            let credential_key = [
                "password", "passwd", "pwd", "secret", "token", "apikey", "api_key", "api-key", "auth",
            ]
            .iter()
            .any(|n| k.ends_with(n));
            if credential_key && v.len() >= 6 && !v.starts_with('<') && !v.starts_with("${") && !v.starts_with("***") {
                return Some("a credential assignment");
            }
        }
        // Long random-looking strings: 32+ token characters with an unbroken run of 16+
        // that mixes upper case, lower case and digits. Paths, ENV_VAR=value pairs and
        // hyphenated names are words joined by separators and never have such a run.
        let alnum = w.len() >= 32 && w.chars().all(|c| c.is_ascii_alphanumeric() || "+/=_-".contains(c));
        let random_run = |r: &str| {
            r.len() >= 16
                && r.chars().any(|c| c.is_ascii_uppercase())
                && r.chars().any(|c| c.is_ascii_lowercase())
                && r.chars().any(|c| c.is_ascii_digit())
        };
        if alnum && w.split(|c: char| !c.is_ascii_alphanumeric()).any(random_run) {
            return Some("a long random-looking string");
        }
    }
    // "password is hunter2" style phrasing.
    let lower = text.to_ascii_lowercase();
    for kw in ["password is ", "password: ", "passphrase is ", "pin is "] {
        if let Some(i) = lower.find(kw) {
            let rest = text[i + kw.len()..].split_whitespace().next().unwrap_or("");
            if rest.len() >= 4 && !rest.starts_with('<') {
                return Some("a password written out");
            }
        }
    }
    None
}

/// Today's local date as YYYY-MM-DD. Asks the OS for the local date (`date` on Unix,
/// PowerShell on Windows — never cmd's interactive `date`), falling back to UTC.
pub fn today() -> String {
    #[cfg(unix)]
    let local = Command::new("date").arg("+%F").output();
    #[cfg(windows)]
    let local = Command::new("powershell")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-Date -Format yyyy-MM-dd",
        ])
        .output();
    #[cfg(not(any(unix, windows)))]
    let local: std::io::Result<std::process::Output> = Err(std::io::ErrorKind::Unsupported.into());
    local
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| is_date(s))
        .unwrap_or_else(utc_date)
}

/// Whether `s` is a `YYYY-MM-DD` date.
pub(crate) fn is_date(s: &str) -> bool {
    s.len() == 10
        && s.bytes().enumerate().all(|(i, b)| {
            if i == 4 || i == 7 {
                b == b'-'
            } else {
                b.is_ascii_digit()
            }
        })
}

/// UTC date from the system clock.
fn utc_date() -> String {
    date_of(std::time::SystemTime::now())
}

/// The UTC date of `t` as YYYY-MM-DD (civil-from-days, H. Hinnant).
pub(crate) fn date_of(t: std::time::SystemTime) -> String {
    let secs = t
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let z = secs.div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

/// `fact` without a leading copy of `date`: agents often start a fact with today's date,
/// which the bullet already carries (`- 2026-01-05 (bot): 2026-01-05: …`). A different
/// leading date is kept, since it may be when the thing happened.
fn strip_date<'a>(fact: &'a str, date: &str) -> &'a str {
    let Some(rest) = fact.strip_prefix(date) else {
        return fact;
    };
    if !rest.starts_with([':', ' ', ',', '-', '—']) {
        return fact;
    }
    let rest = rest.trim_start_matches([':', ' ', ',', '-', '—']);
    if rest.is_empty() { fact } else { rest }
}

fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Append one fact to the vault note for `topic`, creating it when needed. See
/// [`remember_at`] for appending to an existing note outside the vault.
///
/// # Errors
/// An empty, oversized or credential-looking fact, a bad topic or type, or an I/O error.
pub fn remember(
    vault: &Path,
    agent: &str,
    topic: &str,
    fact: &str,
    description: Option<&str>,
    kind: Option<&str>,
    keywords: Option<&str>,
) -> Result<String, String> {
    let target = Target {
        vault,
        into: None,
        backups: vault,
    };
    remember_at(
        &target,
        agent,
        &Fact {
            topic,
            fact,
            description,
            kind,
            keywords,
        },
    )
}

/// One fact to remember, as an agent passes it.
pub struct Fact<'a> {
    pub topic: &'a str,
    pub fact: &'a str,
    /// The note's description, used only when the note is created.
    pub description: Option<&'a str>,
    pub kind: Option<&'a str>,
    pub keywords: Option<&'a str>,
}

/// Where a fact goes.
pub struct Target<'a> {
    /// The `remember` vault: its lock serializes every write, and notes in it are committed.
    pub vault: &'a Path,
    /// An existing note outside the vault to append to instead (e.g. Claude Code's own
    /// memory note on the same topic), so a topic never gets a second note in the vault.
    pub into: Option<&'a Path>,
    /// Where the previous version of an `into` note is saved before it is changed, since
    /// those directories have no git history.
    pub backups: &'a Path,
}

/// How many previous versions of a note outside the vault are kept.
const BACKUPS_PER_NOTE: usize = 10;

/// Append one fact: to `target.into` when given (it must exist), else to the vault note for
/// the topic, creating it when needed.
///
/// # Errors
/// An empty, oversized or credential-looking fact, a bad topic or type, a missing `into`
/// note, or an I/O error.
pub fn remember_at(target: &Target, agent: &str, f: &Fact) -> Result<String, String> {
    let Fact {
        topic,
        fact,
        description,
        kind,
        keywords,
    } = *f;
    let vault = target.vault;
    let fact = fact.trim();
    if fact.is_empty() {
        return Err("`fact` is empty".into());
    }
    if fact.chars().count() > MAX_FACT {
        return Err(format!("`fact` is over {MAX_FACT} characters; store one fact per call"));
    }
    let stem = slugify(topic).ok_or("`topic` needs letters or digits (max 64), e.g. `release-checklist`")?;
    let kind = kind.unwrap_or("project");
    if !TYPES.contains(&kind) {
        return Err(format!("`type` must be one of {}", TYPES.join(", ")));
    }
    for t in [Some(fact), description, keywords, Some(topic)].into_iter().flatten() {
        if let Some(why) = looks_secret(t) {
            return Err(format!(
                "refused: this looks like it contains {why}. Never store credentials; record WHERE the secret lives (file, vault entry), not its value."
            ));
        }
    }

    fs::create_dir_all(vault).map_err(|e| e.to_string())?;
    let lock = File::create(vault.join(".memdex.lock")).map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;

    let path = match target.into {
        Some(p) if p.is_file() => p.to_path_buf(),
        Some(p) => return Err(format!("{} does not exist", p.display())),
        None => vault.join(format!("{stem}.md")),
    };
    let dir = path.parent().unwrap_or(vault);
    let in_vault = dir == vault;
    let date = today();
    let fact = strip_date(fact, &date);
    // Continuation lines are indented so the fact stays one markdown bullet.
    let bullet = format!(
        "- {date} ({agent}): {}\n",
        fact.lines().collect::<Vec<_>>().join("\n  ")
    );
    let created = !path.exists();
    let kw = keywords.and_then(keywords_line);
    let mut saved = None;
    let text = if created {
        let desc = one_line(description.unwrap_or(fact));
        let desc: String = desc.chars().take(150).collect();
        let kw = kw
            .map(|k| format!("keywords: {}\n", yaml_value(&k)))
            .unwrap_or_default();
        format!(
            "---\nname: {stem}\ndescription: {}\n{kw}metadata:\n  type: {kind}\n  source: {agent}\n  created: {date}\n---\n\n{bullet}",
            yaml_value(&desc.replace('\n', " "))
        )
    } else {
        let t = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        if !in_vault {
            saved = Some(backup(&path, &t, target.backups)?);
        }
        let note = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or(stem.clone());
        // Keep the aliases in the frontmatter (where the indexer reads them), unioned with
        // whatever the note already carries.
        let mut t = match keywords {
            Some(k) => merge_keywords(&t, &note, k),
            None => t,
        };
        if !t.ends_with('\n') {
            t.push('\n');
        }
        t.push_str(&bullet);
        t
    };
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = dir.join(format!(".{name}.tmp"));
    {
        let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
        f.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp, &path).map_err(|e| e.to_string())?;
    if in_vault {
        commit(vault, &stem, agent, created);
    }
    drop(lock);
    let note = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or(stem);
    let mut msg = format!(
        "{} `{note}` ({}).",
        if created { "Created" } else { "Added to" },
        path.display()
    );
    if let Some(b) = saved {
        msg.push_str(&format!(" Previous version saved to {}.", b.display()));
    }
    Ok(msg)
}

/// Save `text` (the current version of `note`) under `root`, keeping the newest
/// `BACKUPS_PER_NOTE` versions of that note. Returns the backup's path.
fn backup(note: &Path, text: &str, root: &Path) -> Result<std::path::PathBuf, String> {
    // `<dir>__<stem>`: the note's directory name keeps notes of the same name apart.
    let dir_name = note
        .parent()
        .map(|d| {
            // Claude Code memory dirs are `<project>/memory`: use the project's name.
            let d = if d.file_name().is_some_and(|n| n == "memory") {
                d.parent().unwrap_or(d)
            } else {
                d
            };
            d.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        })
        .unwrap_or_default();
    let stem = note
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let prefix = format!("{dir_name}__{stem}.");
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let path = root.join(format!("{prefix}{nanos:024}.md"));
    fs::write(&path, text).map_err(|e| e.to_string())?;
    let mut old: Vec<std::path::PathBuf> = fs::read_dir(root)
        .map_err(|e| e.to_string())?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(&prefix)))
        .collect();
    // Zero-padded timestamps sort oldest first.
    old.sort();
    for p in old.iter().take(old.len().saturating_sub(BACKUPS_PER_NOTE)) {
        let _ = fs::remove_file(p);
    }
    Ok(path)
}

/// Rewrite notes in the vault: under the vault lock, each file is re-read and passed to
/// `fix`, which returns the new text and how many lines it changed (`None`: no change);
/// changed files are written atomically and committed together as `{agent}: {what}`.
/// Files outside the vault are refused. Returns how many lines changed.
///
/// # Errors
/// A file outside the vault, or an I/O error (files already written stay written).
pub fn rewrite_lines(
    vault: &Path,
    files: &[std::path::PathBuf],
    agent: &str,
    what: &str,
    fix: &dyn Fn(&str) -> Option<(String, usize)>,
) -> Result<usize, String> {
    if let Some(f) = files.iter().find(|f| f.parent() != Some(vault)) {
        return Err(format!("{} is not in the vault {}", f.display(), vault.display()));
    }
    let lock = File::create(vault.join(".memdex.lock")).map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;
    let (mut changed, mut names) = (0, Vec::new());
    for path in files {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let Some((out, n)) = fix(&text).filter(|(_, n)| *n > 0) else {
            continue;
        };
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let tmp = vault.join(format!(".{name}.tmp"));
        {
            let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
            f.write_all(out.as_bytes()).map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
        }
        fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        changed += n;
        names.push(name);
    }
    if !names.is_empty() {
        commit_files(vault, &names, agent, &format!("{agent}: {what} ({changed} lines)"));
    }
    drop(lock);
    Ok(changed)
}

/// Best-effort git commit so every write is attributable and reversible.
fn commit(vault: &Path, stem: &str, agent: &str, created: bool) {
    let msg = format!("{agent}: {} {stem}", if created { "create" } else { "update" });
    commit_files(vault, &[format!("{stem}.md")], agent, &msg);
}

fn commit_files(vault: &Path, files: &[String], agent: &str, msg: &str) {
    if !vault.join(".git").exists() {
        return;
    }
    let ok = Command::new("git")
        .arg("-C")
        .arg(vault)
        .args(["add", "--"])
        .args(files)
        .status()
        .is_ok_and(|s| s.success());
    if ok {
        let _ = Command::new("git")
            .arg("-C")
            .arg(vault)
            .args([
                "-c",
                &format!("user.name=memdex/{agent}"),
                "-c",
                "user.email=memdex@localhost",
            ])
            .args(["commit", "-q", "--no-verify", "-m", msg, "--"])
            .args(files)
            .status();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remember_appends_to_a_note_outside_the_vault_with_backups() {
        let root = std::env::temp_dir().join(format!("memdex-into-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (vault, other, backups) = (root.join("vault"), root.join("proj/memory"), root.join("bk"));
        fs::create_dir_all(&vault).unwrap();
        fs::create_dir_all(&other).unwrap();
        let note = other.join("build-cache.md");
        let orig = "---\nname: build-cache\ndescription: CI cache\n---\n\nKeyed on the lockfile.\n";
        fs::write(&note, orig).unwrap();
        let target = Target {
            vault: &vault,
            into: Some(&note),
            backups: &backups,
        };
        fn f(fact: &str) -> Fact<'_> {
            Fact {
                topic: "build-cache",
                fact,
                description: None,
                kind: None,
                keywords: Some("ci cache"),
            }
        }
        let msg = remember_at(&target, "bot", &f("cleared after the toolchain bump")).unwrap();
        assert!(msg.starts_with("Added to `build-cache`"), "{msg}");
        assert!(msg.contains("Previous version saved to"), "{msg}");
        let t = fs::read_to_string(&note).unwrap();
        assert!(
            t.contains("keywords: ci cache\n") && t.ends_with("(bot): cleared after the toolchain bump\n"),
            "{t}"
        );
        // No twin in the vault, and the backup is the version before the write.
        assert!(!vault.join("build-cache.md").exists());
        let saved: Vec<_> = fs::read_dir(&backups).unwrap().flatten().map(|e| e.path()).collect();
        assert_eq!(saved.len(), 1);
        assert!(
            saved[0]
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("proj__build-cache.")
        );
        assert_eq!(fs::read_to_string(&saved[0]).unwrap(), orig);
        // Only the newest versions are kept.
        for i in 0..BACKUPS_PER_NOTE + 3 {
            remember_at(&target, "bot", &f(&format!("fact number {i}"))).unwrap();
        }
        assert_eq!(fs::read_dir(&backups).unwrap().count(), BACKUPS_PER_NOTE);
        // A note that is gone is an error, not a silent new file.
        let gone = other.join("gone.md");
        let t2 = Target {
            vault: &vault,
            into: Some(&gone),
            backups: &backups,
        };
        assert!(remember_at(&t2, "bot", &f("x")).is_err());
        assert!(!gone.exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rewrite_lines_changes_only_fixed_lines() {
        let vault = std::env::temp_dir().join(format!("memdex-rewrite-{}", std::process::id()));
        let _ = fs::remove_dir_all(&vault);
        fs::create_dir_all(&vault).unwrap();
        let a = vault.join("a.md");
        fs::write(&a, "---\nname: a\n---\n- old x\nkeep\n- old y").unwrap();
        let fix = |t: &str| {
            let n = t.matches("- old ").count();
            (n > 0).then(|| (t.replace("- old ", "- new "), n))
        };
        let n = rewrite_lines(&vault, std::slice::from_ref(&a), "test", "renew", &fix).unwrap();
        assert_eq!(n, 2);
        // Untouched lines and the missing final newline are kept byte for byte.
        assert_eq!(
            fs::read_to_string(&a).unwrap(),
            "---\nname: a\n---\n- new x\nkeep\n- new y"
        );
        assert!(!vault.join(".a.md.tmp").exists());
        let outside = std::env::temp_dir().join("elsewhere.md");
        assert!(rewrite_lines(&vault, &[outside], "test", "x", &fix).is_err());
        let _ = fs::remove_dir_all(&vault);
    }

    #[test]
    fn dates() {
        assert!(is_date(&utc_date()), "{}", utc_date());
        assert!(is_date(&today()));
        assert!(!is_date("Mon Nov  2"));
    }

    #[test]
    fn leading_date_is_not_doubled() {
        let d = "2026-01-05";
        assert_eq!(strip_date("2026-01-05: cache moved", d), "cache moved");
        assert_eq!(strip_date("2026-01-05 memory finding: x", d), "memory finding: x");
        assert_eq!(strip_date("2026-01-05 — done", d), "done");
        // Another date may be when it happened: kept.
        assert_eq!(strip_date("2026-01-04: cache moved", d), "2026-01-04: cache moved");
        // Not a date prefix, or nothing after it.
        assert_eq!(strip_date("2026-01-051 builds", d), "2026-01-051 builds");
        assert_eq!(strip_date("2026-01-05", d), "2026-01-05");
    }

    #[test]
    fn slugs() {
        assert_eq!(slugify("Release Checklist!").unwrap(), "release-checklist");
        assert_eq!(slugify("  ../etc/passwd ").unwrap(), "etc-passwd");
        assert!(slugify("!!!").is_none());
    }

    #[test]
    fn secrets_are_caught() {
        assert!(looks_secret("api key is sk-abcdefghijklmnopqrstuvwx").is_some());
        assert!(looks_secret("set PASSWORD=hunter2hunter2").is_some());
        assert!(looks_secret("url https://x/y?token=abcdef123456").is_some());
        assert!(looks_secret("the root password is Tr0ub4dor").is_some());
        assert!(looks_secret("key aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3zA5").is_some());
        assert!(looks_secret("-----BEGIN OPENSSH PRIVATE KEY-----").is_some());
        // A base64 secret with `/` and `+` still has long random runs.
        assert!(looks_secret("secret wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY9x").is_some());
    }

    #[test]
    fn normal_facts_pass() {
        for ok in [
            "Grafana is on port 3000 (container 3000 → host 3001)",
            "API key lives in ~/.config/agent/env; rotate both copies together",
            "token-gated UI; token URL is in the journal",
            "commit 3f6a9c1e8b2d4f70a5c3e1b9d7f2a4c6e8b0d2f4a6c8e0b2d4f6a8c0e2b4d6f8",
            "password: <stored in Bitwarden>",
            "uuid 123e4567-e89b-12d3-a456-426614174000",
            // Paths, env-var pairs and hyphenated names: words joined by separators.
            "model at models/Example-Org/Big-Model-7B-Instruct-v2-GGUF",
            "set BUILD_CACHE_DIR_FOR_CI_RUNNERS_2026=on",
            "flags --enable-features=VaapiVideoDecoder,UseOzonePlatform2",
            "path /srv/2026/11/04/Report_Final/Version2/Data",
        ] {
            assert!(looks_secret(ok).is_none(), "{ok}");
        }
    }

    #[test]
    fn creates_then_appends() {
        let v = std::env::temp_dir().join(format!("memdex-rem-{}", std::process::id()));
        let _ = fs::remove_dir_all(&v);
        let r = remember(
            &v,
            "bot-a",
            "Build Cache",
            "CI cache is keyed on the lockfile",
            Some("CI cache notes"),
            None,
            Some("build cache, ci, lockfile, pipeline"),
        )
        .unwrap();
        assert!(r.starts_with("Created"));
        // A second write merges its aliases into the same frontmatter line.
        remember(
            &v,
            "claude",
            "build-cache",
            "stale after toolchain bumps\nclear it manually",
            None,
            None,
            Some("CI, artifact cache, Pipeline"),
        )
        .unwrap();
        let t = fs::read_to_string(v.join("build-cache.md")).unwrap();
        assert!(t.starts_with("---\nname: build-cache\ndescription: CI cache notes\n"));
        assert!(
            t.contains("keywords: build cache, ci, lockfile, pipeline, artifact cache\n"),
            "merged, deduped keywords: {t}"
        );
        assert!(t.contains("  source: bot-a\n"));
        assert!(t.contains("(bot-a): CI cache is keyed on the lockfile\n"));
        assert!(t.contains("(claude): stale after toolchain bumps\n  clear it manually\n"));
        // A description with `: ` (the usual "date: what happened") is quoted, so the
        // frontmatter stays valid YAML, and reads back unchanged.
        remember(
            &v,
            "bot-a",
            "deploys",
            "2026-01-04: moved to blue/green \"canary\" first",
            None,
            None,
            None,
        )
        .unwrap();
        let t = fs::read_to_string(v.join("deploys.md")).unwrap();
        assert!(
            t.contains("description: \"2026-01-04: moved to blue/green \\\"canary\\\" first\"\n"),
            "{t}"
        );
        let (meta, _) = crate::index::split_frontmatter(&t);
        assert_eq!(meta.description, "2026-01-04: moved to blue/green \"canary\" first");
        assert!(remember(&v, "bot-a", "x", "PASSWORD=supersecret1", None, None, None).is_err());
        assert!(remember(&v, "bot-a", "x", "fine", None, Some("bogus"), None).is_err());
        // A credential hidden in the aliases is refused too.
        assert!(
            remember(
                &v,
                "bot-a",
                "y",
                "fine",
                None,
                None,
                Some("sk-live-abcdefghijklmnopqrstuvwx")
            )
            .is_err()
        );
        // Aliases are optional and sanitised.
        assert_eq!(keywords_line(" a , b ,A, ,c; ").as_deref(), Some("a, b, c"));
        assert_eq!(keywords_line("   "), None);
        fs::remove_dir_all(&v).unwrap();
    }
}
