//! In-memory full-text index (pure Rust, see `fts.rs`) over Claude Code memory markdown files.
//!
//! The markdown files stay the source of truth: nothing is written back, and the
//! index lives only in RAM. Every query first re-stats the files and re-indexes
//! any that changed, so results never go stale.

use crate::embed::{Embedder, dot};
use crate::fts::{Fts, Phrase};
use crate::transcripts::{ID_BASE, Transcripts};
use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

/// Ranking / chunking knobs. Defaults are the benchmarked best; `memdex bench
/// --tune "w=4,3,1 prefix=1 …"` overrides them for experiments.
#[derive(Clone, Debug)]
pub struct Tuning {
    /// BM25 column weights: note name, heading, body.
    pub w: (f64, f64, f64),
    /// Match word prefixes (`tailscale` also hits `tailscaled`).
    pub prefix: bool,
    /// Drop common English words from queries.
    pub stop: bool,
    /// Max sections from one note in a result list.
    pub per_note: usize,
    /// Sections longer than `max_chunk` are split into pieces of ~`target_chunk`.
    pub max_chunk: usize,
    pub target_chunk: usize,
    /// BM25 weight of the hidden context column (the note's name + description,
    /// indexed with every section but never shown). 0 disables it.
    pub wc: f64,
    /// Snippets show the lines that match the query instead of the section start.
    pub focus: bool,
    /// Rank exact identifier matches (IPs, hostnames, ports) ahead of word matches.
    pub ident: bool,
    /// Weight of the embedding ranking in reciprocal-rank fusion with BM25 (0 = off).
    pub sem: f64,
    /// RRF constant k: higher flattens rank differences.
    pub rrf: f64,
    /// Passage size (chars) for embeddings; a section's score is its best passage.
    pub pass: usize,
    /// Snippet line choice also uses embedding similarity (ties after word matches).
    pub sfocus: bool,
    /// Append the "weak match" hint when fewer than half of the query's words appear in
    /// the top result (see `Index::match_evidence`).
    pub hint: bool,
}

impl Default for Tuning {
    fn default() -> Self {
        // Chosen 2026-11-02 by sweeping 768 configs on 94 tuning questions and confirming on
        // 43 untouched held-out ones (bench/README): note-sized chunks rank best once
        // snippets are query-focused; the hidden context column adds a little MRR.
        Tuning {
            w: (4.0, 3.0, 1.0),
            prefix: true,
            stop: true,
            per_note: 2,
            max_chunk: 4000,
            target_chunk: 3000,
            wc: 1.0,
            focus: true,
            ident: true,
            sem: 0.0,
            rrf: 60.0,
            pass: 400,
            sfocus: false,
            hint: true,
        }
    }
}

impl Tuning {
    pub fn parse(spec: &str) -> Result<Self, String> {
        let mut t = Tuning::default();
        for kv in spec.split_whitespace() {
            let (k, v) = kv.split_once('=').ok_or(format!("bad tune `{kv}`"))?;
            let nums: Vec<f64> = v
                .split(',')
                .map(|x| x.parse::<f64>().map_err(|e| format!("{kv}: {e}")))
                .collect::<Result<_, _>>()?;
            let b = nums.first().copied().unwrap_or(0.0) != 0.0;
            match (k, nums.len()) {
                ("w", 3) => t.w = (nums[0], nums[1], nums[2]),
                ("prefix", 1) => t.prefix = b,
                ("stop", 1) => t.stop = b,
                ("per", 1) => t.per_note = nums[0] as usize,
                ("chunk", 2) => (t.max_chunk, t.target_chunk) = (nums[0] as usize, nums[1] as usize),
                ("wc", 1) => t.wc = nums[0],
                ("focus", 1) => t.focus = b,
                ("ident", 1) => t.ident = b,
                ("sem", 1) => t.sem = nums[0],
                ("rrf", 1) => t.rrf = nums[0],
                ("pass", 1) => t.pass = nums[0] as usize,
                ("sfocus", 1) => t.sfocus = b,
                ("hint", 1) => t.hint = b,
                _ => return Err(format!("bad tune `{kv}`")),
            }
        }
        Ok(t)
    }
}

pub struct Chunk {
    pub heading: String,
    /// Note-level context (name, description and the note's `keywords:` aliases), searchable
    /// but never displayed.
    pub ctx: String,
    pub body: String,
}

/// Which index a search covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Notes,
    History,
    All,
}

impl Source {
    pub fn parse(s: &str) -> Option<Source> {
        match s {
            "notes" => Some(Source::Notes),
            "history" | "transcripts" => Some(Source::History),
            "all" => Some(Source::All),
            _ => None,
        }
    }
}

pub struct Hit {
    pub id: i64,
    pub project: String,
    pub file: String,
    pub heading: String,
    pub body: String,
}

pub type Result<T, E = String> = std::result::Result<T, E>;

/// A note in the index: where it is, the directory-listing entry it came from, and
/// the mtime it was indexed at. Kept in directory order, so a refresh can diff it
/// against a fresh listing position by position (no path building, no hashing).
struct Note {
    path: PathBuf,
    name: OsString,
    dir: usize,
    mtime: SystemTime,
}

pub struct Index {
    fts: Fts,
    /// (directory, label) pairs; the label is what results show as `project`.
    dirs: Vec<(PathBuf, String)>,
    /// Note names (`stem`) or `label/stem` this index must never expose.
    exclude: Vec<String>,
    /// Every indexed note, in directory-listing order.
    paths: Vec<Note>,
    pub tune: Tuning,
    emb: Option<Arc<Embedder>>,
    /// Pick up newly created ~/.claude/projects/*/memory dirs on every refresh.
    pub watch_claude: bool,
    hidden: usize,
    /// Claude Code session transcripts, indexed separately; `None` = disabled.
    /// Built lazily on the first history search, then updated incrementally.
    pub hist: Option<Transcripts>,
    /// Passage embeddings per file: (chunk rowid, unit vector).
    vecs: HashMap<PathBuf, Vec<(i64, Vec<f32>)>>,
}

impl Index {
    pub fn new(dirs: Vec<(PathBuf, String)>, exclude: Vec<String>) -> Result<Self> {
        Self::with_tuning(dirs, exclude, Tuning::default())
    }

    pub fn with_tuning(dirs: Vec<(PathBuf, String)>, exclude: Vec<String>, tune: Tuning) -> Result<Self> {
        Self::with_model(dirs, exclude, tune, None)
    }

    pub fn with_model(
        dirs: Vec<(PathBuf, String)>,
        exclude: Vec<String>,
        tune: Tuning,
        emb: Option<Arc<Embedder>>,
    ) -> Result<Self> {
        let mut idx = Index {
            fts: Fts::default(),
            dirs,
            exclude,
            paths: Vec::new(),
            tune,
            emb,
            vecs: HashMap::new(),
            watch_claude: false,
            hidden: 0,
            hist: None,
        };
        idx.refresh()?;
        Ok(idx)
    }

    /// Label of the configured directory holding `p`.
    pub fn label_of(&self, p: &Path) -> String {
        let parent = p.parent();
        self.dirs
            .iter()
            .find(|(d, _)| Some(d.as_path()) == parent)
            .map(|(_, l)| l.clone())
            .unwrap_or_default()
    }

    fn excluded(&self, label: &str, stem: &str) -> bool {
        self.exclude
            .iter()
            .any(|e| e == stem || *e == format!("{label}/{stem}"))
    }

    /// Every visible `*.md` note name in the configured directories (non-recursive),
    /// as `(directory index, file name)`, and how many were hidden by `exclude`.
    fn listings(&self) -> (Vec<(usize, OsString)>, usize) {
        let mut out = Vec::with_capacity(self.paths.len());
        let mut hidden = 0;
        for (di, (dir, label)) in self.dirs.iter().enumerate() {
            let Ok(rd) = fs::read_dir(dir) else { continue };
            for e in rd.flatten() {
                let name = e.file_name();
                let bytes = name.as_encoded_bytes();
                // MEMORY.md is the index Claude Code already loads into every session.
                if !bytes.ends_with(b".md")
                    || name == "MEMORY.md"
                    || name == "README.md"
                    || bytes.first() == Some(&b'.')
                {
                    continue;
                }
                if !self.exclude.is_empty() && self.excluded(label, &stem(Path::new(&name))) {
                    hidden += 1;
                    continue;
                }
                out.push((di, name));
            }
        }
        (out, hidden)
    }

    /// Re-index files that were added, changed or removed since the last call.
    pub fn refresh(&mut self) -> Result<usize> {
        if self.watch_claude {
            for (d, l) in crate::config::claude_dirs() {
                if !self.dirs.iter().any(|(x, _)| *x == d) {
                    self.dirs.push((d, l));
                }
            }
        }
        // Every query must list the note directories and stat every note. Those two
        // passes are independent, so for a corpus big enough to stat in parallel, run
        // the stats while the listing is read: the slower one sets the cost instead of
        // both adding up.
        let (names, hidden, mtimes) = if threads_for(self.paths.len()) > 1 {
            std::thread::scope(|s| {
                let stats = s.spawn(|| stat_known(&self.paths));
                let (names, hidden) = self.listings();
                (names, hidden, stats.join().unwrap_or_default())
            })
        } else {
            let (names, hidden) = self.listings();
            (names, hidden, stat_known(&self.paths))
        };
        self.hidden = hidden;
        let mut changed = 0;
        // The usual case: the same notes in the same directory order as last time. The
        // listing entry each note came from is kept alongside it, so this check is a
        // name comparison per note, and the paths already held can be re-stat-ed as
        // they are instead of being rebuilt.
        let aligned = names.len() == self.paths.len()
            && names
                .iter()
                .zip(&self.paths)
                .all(|((dir, name), note)| *dir == note.dir && name == &note.name);
        if aligned && mtimes.iter().all(Option::is_some) {
            let touched: Vec<(usize, SystemTime)> = (0..mtimes.len())
                .filter_map(|i| mtimes[i].filter(|m| *m != self.paths[i].mtime).map(|m| (i, m)))
                .collect();
            for (i, mtime) in touched {
                self.paths[i].mtime = mtime;
                changed += 1;
                self.reindex_at(i);
            }
        } else {
            // Notes were added, removed or reordered: build the paths and look the
            // old list up by path.
            let list = stat_all(&self.dirs, &names);
            let mut old: HashMap<PathBuf, SystemTime> = std::mem::take(&mut self.paths)
                .into_iter()
                .map(|n| (n.path, n.mtime))
                .collect();
            for ((dir, name), (path, mtime)) in names.into_iter().zip(list) {
                let Some(mtime) = mtime else { continue };
                if old.remove(&path) != Some(mtime) {
                    changed += 1;
                    self.reindex(&path);
                }
                self.paths.push(Note { path, name, dir, mtime });
            }
            for (path, _) in old {
                self.fts.remove_path(&path.to_string_lossy());
                self.vecs.remove(&path);
                changed += 1;
            }
        }
        // Terms interned above are only in prefix order after a commit.
        self.fts.commit();
        Ok(changed)
    }

    /// Re-index the note at `paths[i]`: its path is moved out so `reindex` can take
    /// `&mut self` (nothing else looks at it meanwhile).
    fn reindex_at(&mut self, i: usize) {
        let path = std::mem::take(&mut self.paths[i].path);
        self.reindex(&path);
        self.paths[i].path = path;
    }

    /// (Re-)index one note file: drop its old sections, then add the current ones.
    fn reindex(&mut self, p: &Path) {
        self.fts.remove_path(&p.to_string_lossy());
        if let Ok(text) = fs::read_to_string(p).map(|t| normalize_newlines(&t)) {
            let file = stem(p);
            let project = self.label_of(p);
            let path = p.to_string_lossy();
            let mut pv = Vec::new();
            for c in chunk_markdown_with(&text, &self.tune) {
                let id = self.fts.insert(&path, &project, &file, &c.heading, &c.ctx, &c.body);
                if let Some(e) = &self.emb {
                    for t in passages(&file, &c, self.tune.pass) {
                        if let Some(v) = e.embed(&t) {
                            pv.push((id, v));
                        }
                    }
                }
            }
            self.vecs.insert(p.to_path_buf(), pv);
        } else {
            self.vecs.remove(p);
        }
    }

    /// Every indexed note as `(path, label)`, in directory order.
    pub fn note_files(&self) -> Vec<(PathBuf, String)> {
        self.paths
            .iter()
            .map(|n| (n.path.clone(), self.dirs[n.dir].1.clone()))
            .collect()
    }

    pub fn file_count(&self) -> usize {
        self.paths.len()
    }

    /// Notes per label (project), most first.
    pub fn notes_by_label(&self) -> Vec<(String, usize)> {
        let mut m: HashMap<String, usize> = HashMap::new();
        for n in &self.paths {
            *m.entry(self.label_of(&n.path)).or_default() += 1;
        }
        let mut v: Vec<(String, usize)> = m.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    }

    pub fn model_name(&self) -> Option<String> {
        self.emb.as_ref().map(|e| e.name.clone())
    }

    pub fn section_count(&self) -> usize {
        self.fts.len()
    }

    pub fn dir_count(&self) -> usize {
        self.dirs.len()
    }

    /// Notes skipped because of `exclude` at the last refresh.
    pub fn hidden_count(&self) -> usize {
        self.hidden
    }

    /// Bring the history index up to date and describe it (None if disabled).
    pub fn history_stats(&mut self) -> Option<(crate::transcripts::HistStats, std::time::Duration)> {
        let hist = self.hist.as_mut()?;
        let t = std::time::Instant::now();
        hist.refresh(&crate::config::claude_project_dirs());
        Some((hist.stats(), t.elapsed()))
    }

    /// Hybrid search: BM25 over words (+ trigram fallback for identifiers like IPs),
    /// fused with embedding similarity when a model is loaded, then at most
    /// `per_note` sections per note.
    /// Notes only (the default everywhere except an explicit `source`).
    pub fn search(&mut self, query: &str, limit: usize, project: Option<&str>) -> Result<Vec<Hit>> {
        self.search_in(query, limit, project, Source::Notes)
    }

    /// Search curated notes, past conversations (transcripts), or both. With `All`,
    /// the two rankings are merged by reciprocal rank so neither index's score scale
    /// dominates; ties go to notes.
    pub fn search_in(&mut self, query: &str, limit: usize, project: Option<&str>, source: Source) -> Result<Vec<Hit>> {
        let ids = match source {
            Source::Notes => self.note_ids(query, limit, project)?,
            Source::History => self.history_ids(query, limit, project),
            Source::All => {
                let notes = self.note_ids(query, limit, project)?;
                let hist = self.history_ids(query, limit, project);
                let k = 60.0;
                let mut score: HashMap<i64, f64> = HashMap::new();
                for (r, id) in notes.iter().enumerate() {
                    *score.entry(*id).or_default() += 1.0 / (k + r as f64 + 1.0) + 1e-9;
                }
                for (r, id) in hist.iter().enumerate() {
                    *score.entry(*id).or_default() += 1.0 / (k + r as f64 + 1.0);
                }
                let mut v: Vec<(i64, f64)> = score.into_iter().collect();
                v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                v.into_iter().map(|(id, _)| id).collect()
            }
        };
        // Keep at most `per_note` sections per note (or per session) so one long
        // note can't crowd every other note out of the results.
        let mut per: HashMap<String, usize> = HashMap::new();
        let mut hits = Vec::new();
        for h in ids.into_iter().filter_map(|id| self.hit(id)) {
            let n = per.entry(format!("{}/{}", h.project, h.file)).or_default();
            if *n < self.tune.per_note {
                *n += 1;
                hits.push(h);
                if hits.len() == limit {
                    break;
                }
            }
        }
        Ok(hits)
    }

    /// Transcript ids, best first: identifiers, then words, then substrings.
    fn history_ids(&mut self, query: &str, limit: usize, project: Option<&str>) -> Vec<i64> {
        const POOL: usize = 40;
        let Some(hist) = self.hist.as_mut() else { return vec![] };
        hist.refresh(&crate::config::claude_project_dirs());
        let phrases = query_phrases(query, self.tune.prefix, self.tune.stop);
        let ((wf, wh, wb), wc) = (self.tune.w, self.tune.wc);
        let terms = substring_terms(query);
        let idents: Vec<String> = terms.iter().filter(|t| is_identifier(t)).cloned().collect();
        let mut ids = if self.tune.ident && !idents.is_empty() {
            hist.substring(&idents, project, POOL)
        } else {
            Vec::new()
        };
        for id in hist.search(&phrases, [wf, wh, wc, wb], project, POOL) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        // Substrings are a full scan per term; when every term was already an
        // identifier the ranking above covered them all.
        if ids.len() < limit && (idents.len() != terms.len() || !self.tune.ident) {
            for id in hist.substring(&terms, project, POOL) {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// Note ids, best first (before the per-note cap).
    fn note_ids(&mut self, query: &str, limit: usize, project: Option<&str>) -> Result<Vec<i64>> {
        const POOL: usize = 40;
        self.refresh()?;
        let bm = self.bm_ids(query, limit, project);
        let ranked = match self.semantic(query, project, POOL) {
            Some(sem) => {
                // Reciprocal-rank fusion: robust to the two scores' different scales.
                let k = self.tune.rrf;
                let mut score: HashMap<i64, f64> = HashMap::new();
                for (r, h) in bm.iter().enumerate() {
                    *score.entry(*h).or_default() += 1.0 / (k + r as f64 + 1.0);
                }
                for (r, (id, _)) in sem.iter().enumerate() {
                    *score.entry(*id).or_default() += self.tune.sem / (k + r as f64 + 1.0);
                }
                let mut ids: Vec<(i64, f64)> = score.into_iter().collect();
                ids.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                ids.into_iter().take(POOL).map(|(id, _)| id).collect()
            }
            None => bm,
        };
        Ok(ranked)
    }

    /// The pooled section ranking before fusion: identifier matches, then BM25, then
    /// (when that leaves too few) the substring scan.
    fn bm_ids(&mut self, query: &str, limit: usize, project: Option<&str>) -> Vec<i64> {
        const POOL: usize = 40;
        let phrases = query_phrases(query, self.tune.prefix, self.tune.stop);
        let ((wf, wh, wb), wc) = (self.tune.w, self.tune.wc);
        // Identifiers (IPs, hostnames, paths, ports) first, matched exactly: the word
        // index splits `192.0.2.10` into common tokens like `10` that match everywhere.
        let terms = substring_terms(query);
        let idents: Vec<String> = terms.iter().filter(|t| is_identifier(t)).cloned().collect();
        let mut bm: Vec<i64> = if self.tune.ident && !idents.is_empty() {
            self.fts.substring(&idents, project, POOL)
        } else {
            Vec::new()
        };
        for id in self.fts.search(&phrases, [wf, wh, wc, wb], project, POOL) {
            if !bm.contains(&id) {
                bm.push(id);
            }
        }
        // Substrings are a full scan per term; when every term was already an
        // identifier the ranking above covered them all.
        if bm.len() < limit && (idents.len() != terms.len() || !self.tune.ident) {
            for id in self.fts.substring(&terms, project, POOL) {
                if !bm.contains(&id) {
                    bm.push(id);
                }
            }
        }
        bm
    }

    /// Whether the results are a weak match for the query: fewer than half of the query's
    /// words appear in the top result, so the agent should retry with other words.
    ///
    /// False for an exact identifier lookup (an IP or hostname in the note), even when no
    /// other word matches: that is strong evidence. Measured on the private sets this
    /// fires on 61% of the top-3 misses and 4.3% of the hits.
    pub fn weak_match(&self, query: &str, hits: &[Hit]) -> bool {
        if !self.tune.hint {
            return false;
        }
        self.match_evidence(query, hits)
            .is_some_and(|(matched, total)| matched * 2 < total)
    }

    /// How many of the query's words the top hit contains, out of how many the query has;
    /// `None` when the top hit is an exact identifier lookup (always a strong match) or
    /// the query has no words worth counting.
    fn match_evidence(&self, query: &str, hits: &[Hit]) -> Option<(usize, usize)> {
        let top = hits.first()?;
        let low = format!("{}\n{}", top.heading, top.body).to_lowercase();
        let exact_ident = substring_terms(query)
            .iter()
            .filter(|t| is_identifier(t))
            .any(|t| low.contains(&t.to_lowercase()));
        if exact_ident {
            return None;
        }
        let stems = query_stems(query);
        if stems.is_empty() {
            return None;
        }
        let matched = stems.iter().filter(|s| low.contains(s.as_str())).count();
        Some((matched, stems.len()))
    }

    /// Sections ranked by their best passage's cosine similarity to the query.
    fn semantic(&self, query: &str, project: Option<&str>, n: usize) -> Option<Vec<(i64, f32)>> {
        if self.tune.sem <= 0.0 {
            return None;
        }
        let q = self.emb.as_ref()?.embed(query)?;
        let mut best: HashMap<i64, f32> = HashMap::new();
        for (p, vs) in &self.vecs {
            if project.is_some_and(|pr| !self.label_of(p).contains(pr)) {
                continue;
            }
            for (id, v) in vs {
                let s = dot(&q, v);
                let b = best.entry(*id).or_insert(f32::MIN);
                if s > *b {
                    *b = s;
                }
            }
        }
        let mut v: Vec<(i64, f32)> = best.into_iter().collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(n);
        Some(v)
    }

    fn hit(&self, id: i64) -> Option<Hit> {
        let doc = if id >= ID_BASE {
            self.hist.as_ref()?.get(id)
        } else {
            self.fts.get(id)
        };
        doc.map(|d| Hit {
            id,
            project: d.project.clone(),
            file: d.file.clone(),
            heading: d.heading.clone(),
            body: d.body.clone(),
        })
    }

    /// When a note hit was last updated: the newest dated bullet in its section
    /// (`- 2026-11-09 (agent): …`, as `remember` writes them), else the note file's
    /// modification date (UTC). `None` for transcript hits, which carry their own date.
    pub fn updated(&self, h: &Hit) -> Option<String> {
        if h.id >= crate::transcripts::ID_BASE {
            return None;
        }
        if let Some(d) = h.body.lines().filter_map(bullet_date).max() {
            return Some(d.to_string());
        }
        self.paths
            .iter()
            .find(|n| self.dirs[n.dir].1 == h.project && n.path.file_stem().is_some_and(|s| *s == *h.file))
            .map(|n| crate::remember::date_of(n.mtime))
    }

    /// The `name: description` summary of the note a hit's section belongs to (its
    /// `(summary)` section, indexed just before the note's other sections).
    pub fn summary_of(&self, h: &Hit) -> Option<&str> {
        if h.id >= crate::transcripts::ID_BASE || h.heading == "(summary)" {
            return None;
        }
        (1..h.id)
            .rev()
            .map_while(|id| self.fts.get(id).filter(|d| d.file == h.file && d.project == h.project))
            .find(|d| d.heading == "(summary)")
            .map(|d| d.body.as_str())
    }

    /// What an agent sees for one hit: query-focused lines when `focus` is on
    /// (word matches first, then — with `sfocus` — embedding similarity).
    pub fn snippet(&self, body: &str, query: &str, budget: usize) -> String {
        if !self.tune.focus {
            let cut: String = body.chars().take(budget).collect();
            return if cut.len() < body.len() {
                format!("{cut}…")
            } else {
                cut
            };
        }
        let qv = if self.tune.sfocus {
            self.emb.as_ref().and_then(|e| e.embed(query).map(|v| (e, v)))
        } else {
            None
        };
        match qv {
            Some((e, v)) => focus_snippet_with(body, query, budget, &|l: &str| {
                e.embed(l).map(|lv| dot(&v, &lv)).unwrap_or(0.0)
            }),
            None => focus_snippet(body, query, budget),
        }
    }

    pub fn chunk(&mut self, id: i64) -> Result<Option<Hit>> {
        self.refresh()?;
        Ok(self.hit(id))
    }

    /// Locate a memory file by name (with or without `.md`), optionally scoped to a project.
    /// Also takes the `project/file` form search results print (`home/build-cache`).
    pub fn find_file(&self, name: &str, project: Option<&str>) -> Result<PathBuf, String> {
        let (want, label) = split_note_ref(name);
        let project = project.or(label);
        if want.is_empty() || want.contains(['/', '\\']) || want.contains("..") {
            return Err("file must be a note name like `release-checklist` (or `project/release-checklist`)".into());
        }
        let mut found: Vec<&PathBuf> = self
            .paths
            .iter()
            .map(|n| &n.path)
            .filter(|p| stem(p) == want)
            .filter(|p| project.is_none_or(|pr| self.label_of(p).contains(pr)))
            .collect();
        // `home` is a substring of other labels too: an exact label match wins.
        if let Some(pr) = project
            && found.len() > 1
            && found.iter().any(|p| self.label_of(p) == pr)
        {
            found.retain(|p| self.label_of(p) == pr);
        }
        found.sort();
        match found.len() {
            0 => {
                let like = self.similar_names(want, 5);
                Err(if like.is_empty() {
                    format!("no memory file named `{want}`; use `search` to find it")
                } else {
                    format!("no memory file named `{want}`; did you mean: {}?", like.join(", "))
                })
            }
            1 => Ok(found[0].clone()),
            _ => Err(format!(
                "`{want}` exists in several projects ({}); pass `project`",
                found.iter().map(|p| self.label_of(p)).collect::<Vec<_>>().join(", ")
            )),
        }
    }

    /// Up to `n` note names resembling `name`, best first, as `project/name`: names that
    /// contain it (or that it contains) rank above names sharing a word with it.
    pub fn similar_names(&self, name: &str, n: usize) -> Vec<String> {
        let want = name.to_ascii_lowercase();
        let words: Vec<&str> = want.split(['-', '_', ' ']).filter(|w| w.len() >= 3).collect();
        let mut scored: Vec<(usize, String)> = self
            .paths
            .iter()
            .filter_map(|note| {
                let s = stem(&note.path);
                let l = s.to_ascii_lowercase();
                if l == want {
                    return None;
                }
                let contains = l.contains(&want) || (l.len() >= 3 && want.contains(&l));
                let shared = l
                    .split(['-', '_'])
                    .filter(|w| w.len() >= 3 && words.contains(w))
                    .count();
                let score = usize::from(contains) * 100 + shared;
                (score > 0).then(|| (score, format!("{}/{s}", self.label_of(&note.path))))
            })
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored.dedup_by(|a, b| a.1 == b.1);
        scored.into_iter().take(n).map(|(_, s)| s).collect()
    }

    /// The note name a `remember` topic should write to. Agents often pass a note the
    /// way search shows it (`shared/build-cache`) or prefix it with a project label
    /// (`projects-webshop-build-cache`); both would create a duplicate of an existing note.
    /// A `label/` prefix is always dropped; a `label-` prefix only when what is left
    /// names an existing note (so `home-assistant` stays as it is).
    pub fn resolve_topic(&self, topic: &str) -> String {
        let (name, _) = split_note_ref(topic.trim());
        let Some(slug) = crate::remember::slugify(name) else {
            return topic.to_string();
        };
        let exists = |s: &str| self.paths.iter().any(|n| stem(&n.path).eq_ignore_ascii_case(s));
        if exists(&slug) {
            return slug;
        }
        // Claude Code labels are `projects-<dir>`, so a bare `projects-` prefix counts too.
        let prefixes = self.dirs.iter().map(|(_, l)| l.as_str()).chain(["projects"]);
        for p in prefixes {
            if let Some(rest) = slug.strip_prefix(p).and_then(|r| r.strip_prefix('-'))
                && exists(rest)
            {
                return rest.to_string();
            }
        }
        slug
    }
}

impl Index {
    /// The existing note outside `vault` that a `remember` on `stem` should append to: when
    /// the vault has no `stem` note and exactly one other indexed note has that name (e.g.
    /// Claude Code's own memory note on the topic). `None`: write to the vault as usual.
    pub fn note_outside_vault(&self, stem: &str, vault: &Path) -> Option<PathBuf> {
        let named = |n: &&Note| self::stem(&n.path).eq_ignore_ascii_case(stem);
        if self.paths.iter().filter(named).any(|n| n.path.parent() == Some(vault)) {
            return None;
        }
        let mut found = self.paths.iter().filter(named);
        match (found.next(), found.next()) {
            (Some(n), None) => Some(n.path.clone()),
            _ => None,
        }
    }
}

/// `project/name.md` → (`name`, Some(`project`)); a bare `name` → (`name`, None).
fn split_note_ref(r: &str) -> (&str, Option<&str>) {
    let (label, name) = match r.rsplit_once('/') {
        Some((l, n)) => (Some(l.trim()).filter(|l| !l.is_empty()), n),
        None => (None, r),
    };
    let name = name.trim();
    (name.strip_suffix(".md").unwrap_or(name), label)
}

/// Texts embedded for one section: note name + heading as context, then the body
/// in pieces of ~`pass` chars at line boundaries.
fn passages(file: &str, c: &Chunk, pass: usize) -> Vec<String> {
    let prefix = format!("{} {}", file.replace(['-', '_'], " "), c.heading);
    let pass = if pass == 0 { usize::MAX } else { pass };
    let mut out = Vec::new();
    let mut cur = String::new();
    for l in c.body.lines().filter(|l| !l.trim().is_empty()) {
        if !cur.is_empty() && cur.len() + l.len() > pass {
            out.push(format!("{prefix}\n{cur}"));
            cur.clear();
        }
        cur.push_str(l);
        cur.push('\n');
    }
    if !cur.is_empty() || out.is_empty() {
        out.push(format!("{prefix}\n{cur}"));
    }
    out
}

/// Notes saved on Windows use CRLF; the parser expects `\n`.
fn normalize_newlines(t: &str) -> String {
    if t.contains('\r') {
        t.replace("\r\n", "\n")
    } else {
        t.to_string()
    }
}

/// mtime of every already-known note path, stat-ed in parallel: the stat pass is the
/// biggest cost of a query on a large corpus, and it needs no path building.
fn stat_known(notes: &[Note]) -> Vec<Option<SystemTime>> {
    let threads = threads_for(notes.len());
    if threads == 1 {
        return notes
            .iter()
            .map(|n| fs::symlink_metadata(&n.path).and_then(|m| m.modified()).ok())
            .collect();
    }
    let mut out: Vec<Option<SystemTime>> = vec![None; notes.len()];
    let chunk = notes.len().div_ceil(threads);
    std::thread::scope(|s| {
        for (ns, os) in notes.chunks(chunk).zip(out.chunks_mut(chunk)) {
            s.spawn(move || {
                for (n, o) in ns.iter().zip(os) {
                    *o = fs::symlink_metadata(&n.path).and_then(|m| m.modified()).ok();
                }
            });
        }
    });
    out
}

/// `(path, mtime)` for every listed note name, built and stat-ed in parallel: on a
/// large corpus this fan-out is the biggest cost of a query.
fn stat_all(dirs: &[(PathBuf, String)], names: &[(usize, OsString)]) -> Vec<(PathBuf, Option<SystemTime>)> {
    let one = |(di, name): &(usize, OsString)| {
        let p = dirs[*di].0.join(name);
        let m = fs::symlink_metadata(&p).and_then(|m| m.modified()).ok();
        (p, m)
    };
    let threads = threads_for(names.len());
    if threads == 1 {
        return names.iter().map(one).collect();
    }
    let chunk = names.len().div_ceil(threads);
    std::thread::scope(|s| {
        let workers: Vec<_> = names
            .chunks(chunk)
            .map(|c| s.spawn(move || c.iter().map(one).collect::<Vec<_>>()))
            .collect();
        workers.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    })
}

/// How many threads to spend on `n` independent stats.
fn threads_for(n: usize) -> usize {
    const MIN_FILES: usize = 512;
    const MAX_THREADS: usize = 8;
    if n < MIN_FILES {
        return 1;
    }
    static CPUS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cpus = *CPUS.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    cpus.clamp(1, MAX_THREADS)
}

/// The date a dated bullet starts with (`- 2026-11-09 (agent): …`, `* 2026-11-09: …`).
fn bullet_date(line: &str) -> Option<&str> {
    let rest = line.trim_start();
    let rest = rest.strip_prefix("- ").or_else(|| rest.strip_prefix("* "))?;
    let d = rest.get(..10)?;
    crate::remember::is_date(d).then_some(d)
}

fn stem(p: &Path) -> String {
    p.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from", "how", "i", "in", "is", "it", "me",
    "my", "of", "on", "or", "that", "the", "this", "to", "was", "what", "when", "where", "which", "who", "why", "with",
    "you", "your", "we", "our", "can", "should", "about", "use", "used",
];

/// Free text → OR-ed query phrases: unicode61 tokens minus stopwords (consecutive
/// repeats dropped), Porter-stemmed, optionally as prefixes — exactly what the
/// previous SQLite FTS5 query `"w1"* OR "w2"* …` matched.
pub fn query_phrases(q: &str, prefix: bool, stop: bool) -> Vec<Phrase> {
    let mut raw: Vec<String> = crate::porter::raw_tokens(q)
        .into_iter()
        .filter(|t| !(stop && STOPWORDS.contains(&t.as_str())))
        .collect();
    raw.dedup();
    raw.into_iter()
        .map(|t| Phrase {
            term: crate::porter::stem(&t),
            prefix,
        })
        .collect()
}

/// Clearly identifier-shaped (matched exactly, ahead of word matches): IPs and other
/// dotted names with 3+ parts, `name.tld`, ports (`:8080`, `host:8080`), `user@host`.
/// Versions (`7.1`), short paths and snake_case stay with the word index, which
/// handles them better (measured on the bench sets).
pub fn is_identifier(t: &str) -> bool {
    let t = t.trim_end_matches(|c: char| !c.is_alphanumeric());
    if let Some((host, port)) = t.rsplit_once(':')
        && port.len() >= 2
        && port.chars().all(|c| c.is_ascii_digit())
    {
        return host.is_empty() || host.chars().any(|c| c.is_alphanumeric());
    }
    if t.contains('@') && t.contains('.') {
        return true;
    }
    let parts: Vec<&str> = t.split('.').collect();
    match parts.len() {
        0 | 1 => false,
        2 => {
            parts[0].chars().any(|c| c.is_alphabetic())
                && (2..=6).contains(&parts[1].len())
                && parts[1].chars().all(|c| c.is_ascii_alphabetic())
        }
        _ => parts
            .iter()
            .all(|p| !p.is_empty() && p.chars().all(|c| c.is_alphanumeric() || c == '-')),
    }
}

/// Raw whitespace-separated terms (≥3 chars) for substring search, so
/// `203.0.113.7` or `build-7f3a` match even though the word index splits them.
pub fn substring_terms(q: &str) -> Vec<String> {
    q.split_whitespace()
        .map(|t| t.trim_matches(|c: char| "?!,;:()[]{}'\"`".contains(c)))
        .filter(|t| t.chars().count() >= 3 && !STOPWORDS.contains(&t.to_lowercase().as_str()))
        .map(str::to_string)
        .collect()
}

/// Lowercased query words (stopwords dropped), cut to a 5-char stem so
/// `migrations` still finds `migration`. Used to pick snippet lines.
fn query_stems(q: &str) -> Vec<String> {
    let mut v: Vec<String> = q
        .split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .filter(|t| t.len() > 1 && !STOPWORDS.contains(&t.as_str()))
        .map(|t| t.chars().take(5).collect())
        .collect();
    v.sort();
    v.dedup();
    v
}

/// Up to `budget` chars of `body`, preferring the lines that contain the most
/// query words; kept in original order with `…` marking gaps.
pub fn focus_snippet(body: &str, query: &str, budget: usize) -> String {
    focus_snippet_with(body, query, budget, &|_| 0.0)
}

/// `sim` breaks ties between lines with equal word matches (e.g. embedding similarity).
pub fn focus_snippet_with(body: &str, query: &str, budget: usize, sim: &dyn Fn(&str) -> f32) -> String {
    if body.chars().count() <= budget {
        return body.to_string();
    }
    let stems = query_stems(query);
    let lines: Vec<&str> = body.lines().filter(|l| !l.trim().is_empty()).collect();
    let score = |l: &str| {
        let low = l.to_lowercase();
        stems.iter().filter(|s| low.contains(s.as_str())).count()
    };
    // Each line's rank, computed once (sorting would otherwise lowercase a line per
    // comparison). Among lines that match equally well, newer dated bullets first: a note
    // that has been appended to over time keeps its current state at the bottom.
    let keys: Vec<_> = lines
        .iter()
        .map(|l| {
            (
                std::cmp::Reverse(score(l)),
                std::cmp::Reverse(bullet_date(l)),
                std::cmp::Reverse((sim(l) * 1e6) as i64),
            )
        })
        .collect();
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by_key(|&i| (keys[i], i));
    let mut keep = vec![false; lines.len()];
    let mut used = 0;
    for &i in &order {
        let len = lines[i].chars().count() + 1;
        if used + len <= budget {
            keep[i] = true;
            used += len;
        } else if used == 0 {
            // A single over-long line: centre a window on its first match.
            let low = lines[i].to_lowercase();
            let at = stems.iter().filter_map(|s| low.find(s.as_str())).min().unwrap_or(0);
            let chars: Vec<char> = lines[i].chars().collect();
            let char_at = lines[i][..at.min(lines[i].len())].chars().count();
            let start = char_at
                .saturating_sub(budget / 3)
                .min(chars.len().saturating_sub(budget));
            let end = (start + budget).min(chars.len());
            let pre = if start > 0 { "…" } else { "" };
            let post = if end < chars.len() { "…" } else { "" };
            return format!("{pre}{}{post}", chars[start..end].iter().collect::<String>());
        }
    }
    let mut out = String::new();
    let mut prev_kept = true;
    for (i, l) in lines.iter().enumerate() {
        if keep[i] {
            if !prev_kept || (i > 0 && out.is_empty()) {
                out.push_str("…\n");
            }
            out.push_str(l);
            out.push('\n');
        }
        prev_kept = keep[i];
    }
    if !prev_kept {
        out.push('…');
    }
    out.trim_end().to_string()
}

/// Split a memory note into searchable sections. The frontmatter `name` and
/// `description` become a summary chunk; each heading starts a new chunk; long
/// sections are split at blank lines or top-level bullets.
#[cfg(test)]
pub fn chunk_markdown(text: &str) -> Vec<Chunk> {
    chunk_markdown_with(text, &Tuning::default())
}

pub fn chunk_markdown_with(text: &str, t: &Tuning) -> Vec<Chunk> {
    let (meta, body) = split_frontmatter(text);
    let mut out = Vec::new();
    let mut ctx = String::new();
    if !meta.is_empty() {
        if !meta.name.is_empty() || !meta.description.is_empty() {
            ctx = format!("{}: {}", meta.name, meta.description);
        }
        if !meta.keywords.is_empty() {
            // Aliases the note itself does not spell out (categories, symptoms, the words
            // someone would ask with). Hidden, like the name/description context.
            if !ctx.is_empty() {
                ctx.push_str(" · ");
            }
            ctx.push_str(&meta.keywords);
        }
        out.push(Chunk {
            heading: "(summary)".into(),
            // The summary shows name + description; its aliases are context only.
            ctx: meta.keywords.clone(),
            body: if meta.name.is_empty() && meta.description.is_empty() {
                String::new()
            } else {
                format!("{}: {}", meta.name, meta.description)
            },
        });
    }
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut cur = String::new();
    let flush = |stack: &[(usize, String)], cur: &mut String, out: &mut Vec<Chunk>| {
        let heading = stack.iter().map(|(_, h)| h.as_str()).collect::<Vec<_>>().join(" > ");
        for piece in split_long(cur.trim(), t.max_chunk, t.target_chunk) {
            out.push(Chunk {
                heading: heading.clone(),
                ctx: ctx.clone(),
                body: piece,
            });
        }
        cur.clear();
    };
    let mut in_code = false;
    for line in body.lines() {
        if line.trim_start().starts_with("```") {
            in_code = !in_code;
        }
        let level = line.chars().take_while(|&c| c == '#').count();
        if !in_code && (1..=6).contains(&level) && line[level..].starts_with(' ') {
            flush(&stack, &mut cur, &mut out);
            stack.retain(|(l, _)| *l < level);
            stack.push((level, line[level..].trim().to_string()));
            continue;
        }
        cur.push_str(line);
        cur.push('\n');
    }
    flush(&stack, &mut cur, &mut out);
    out
}

/// The note frontmatter fields memdex uses.
#[derive(Default, PartialEq, Eq)]
pub struct Meta {
    pub name: String,
    pub description: String,
    /// `keywords: a, b, c` — search aliases written by the agent that saved the note.
    pub keywords: String,
}

impl Meta {
    pub fn is_empty(&self) -> bool {
        self.name.is_empty() && self.description.is_empty() && self.keywords.is_empty()
    }
}

/// A frontmatter value written as YAML: plain when a YAML parser reads it back unchanged,
/// otherwise double-quoted. Plain `a: b` is a YAML error and ` #` starts a comment, so
/// descriptions like "2026-01-05: moved the cache" must be quoted.
pub fn yaml_value(s: &str) -> String {
    const INDICATORS: &[char] = &[
        '-', '?', ':', ',', '[', ']', '{', '}', '#', '&', '*', '!', '|', '>', '\'', '"', '%', '@', '`',
    ];
    let plain = !s.is_empty()
        && s == s.trim()
        && !s.starts_with(INDICATORS)
        && !s.contains(": ")
        && !s.ends_with(':')
        && !s.contains(" #")
        && !s.contains(['\n', '\t', '\r'])
        && !matches!(
            s.to_ascii_lowercase().as_str(),
            "true" | "false" | "null" | "yes" | "no" | "on" | "off" | "~"
        );
    if plain {
        return s.to_string();
    }
    let mut q = String::with_capacity(s.len() + 2);
    q.push('"');
    for c in s.chars() {
        match c {
            '\\' => q.push_str("\\\\"),
            '"' => q.push_str("\\\""),
            '\n' => q.push_str("\\n"),
            '\t' => q.push_str("\\t"),
            '\r' => q.push_str("\\r"),
            c => q.push(c),
        }
    }
    q.push('"');
    q
}

/// A YAML scalar's text: double-quoted (with `\` escapes), single-quoted (`''` for `'`)
/// or plain.
pub fn yaml_unquote(v: &str) -> String {
    let v = v.trim();
    if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
        let mut out = String::with_capacity(v.len());
        let mut it = v[1..v.len() - 1].chars();
        while let Some(c) = it.next() {
            if c != '\\' {
                out.push(c);
                continue;
            }
            match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some(o) => out.push(o),
                None => {}
            }
        }
        return out;
    }
    if v.len() >= 2 && v.starts_with('\'') && v.ends_with('\'') {
        return v[1..v.len() - 1].replace("''", "'");
    }
    v.to_string()
}

/// A note's frontmatter fields and the text after it.
pub fn split_frontmatter(text: &str) -> (Meta, &str) {
    let Some(rest) = text.strip_prefix("---\n") else {
        return (Meta::default(), text);
    };
    let Some(end) = rest.find("\n---") else {
        return (Meta::default(), text);
    };
    let fm = &rest[..end];
    let body = rest[end + 4..].trim_start_matches('-').trim_start_matches('\n');
    let get = |key: &str| {
        fm.lines()
            .find_map(|l| l.trim().strip_prefix(key).map(yaml_unquote))
            .unwrap_or_default()
    };
    (
        Meta {
            name: get("name:"),
            description: get("description:"),
            keywords: get("keywords:"),
        },
        body,
    )
}

/// Split at paragraph breaks or top-level bullets, packing pieces up to `target`.
fn split_long(s: &str, max: usize, target: usize) -> Vec<String> {
    if s.is_empty() {
        return vec![];
    }
    if s.len() <= max {
        return vec![s.to_string()];
    }
    let mut blocks: Vec<String> = Vec::new();
    let mut b = String::new();
    for line in s.lines() {
        let boundary =
            line.trim().is_empty() || line.starts_with("- ") || line.starts_with("* ") || line.starts_with("**");
        if boundary && !b.trim().is_empty() {
            blocks.push(std::mem::take(&mut b));
        }
        if !line.trim().is_empty() {
            b.push_str(line);
            b.push('\n');
        }
    }
    if !b.trim().is_empty() {
        blocks.push(b);
    }
    let mut out = Vec::new();
    let mut acc = String::new();
    for blk in blocks {
        if !acc.is_empty() && acc.len() + blk.len() > target {
            out.push(acc.trim().to_string());
            acc.clear();
        }
        acc.push_str(&blk);
    }
    if !acc.trim().is_empty() {
        out.push(acc.trim().to_string());
    }
    out
}

/// Return a file's text without frontmatter, or only the sections whose heading
/// contains `section` (case-insensitive), each including its sub-sections.
pub fn read_file(path: &Path, section: Option<&str>) -> Result<String, String> {
    let text = normalize_newlines(&fs::read_to_string(path).map_err(|e| e.to_string())?);
    let (_, body) = split_frontmatter(&text);
    let Some(sec) = section.map(str::to_lowercase) else {
        return Ok(body.to_string());
    };
    let mut out = String::new();
    let mut take_level: Option<usize> = None;
    let mut in_code = false;
    for line in body.lines() {
        if line.trim_start().starts_with("```") {
            in_code = !in_code;
        }
        let level = line.chars().take_while(|&c| c == '#').count();
        let is_heading = !in_code && (1..=6).contains(&level) && line[level..].starts_with(' ');
        if is_heading {
            if take_level.is_some_and(|l| level <= l) {
                take_level = None;
            }
            if take_level.is_none() && line.to_lowercase().contains(&sec) {
                take_level = Some(level);
            }
        }
        if take_level.is_some() {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !out.is_empty() {
        return Ok(out);
    }
    // Most notes use **bold lead-ins** instead of headings: fall back to the
    // paragraphs / top-level bullets that mention the term.
    let blocks: Vec<String> = split_long_all(body)
        .into_iter()
        .filter(|b| b.to_lowercase().contains(&sec))
        .collect();
    if blocks.is_empty() {
        Err(format!("nothing in this file mentions `{sec}`"))
    } else {
        Ok(blocks.join("\n…\n"))
    }
}

/// Every paragraph / top-level bullet block, unpacked (no size packing).
fn split_long_all(s: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut b = String::new();
    for line in s.lines() {
        let boundary =
            line.trim().is_empty() || line.starts_with("- ") || line.starts_with("* ") || line.starts_with("**");
        if boundary && !b.trim().is_empty() {
            blocks.push(std::mem::take(&mut b).trim().to_string());
        }
        if !line.trim().is_empty() {
            b.push_str(line);
            b.push('\n');
        }
    }
    if !b.trim().is_empty() {
        blocks.push(b.trim().to_string());
    }
    blocks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontmatter_becomes_summary_and_headings_nest() {
        let md = "---\nname: db\ndescription: Database notes\nmetadata:\n  type: project\n---\n\nintro\n# A\none\n## B\ntwo\n# C\nthree\n";
        let c = chunk_markdown(md);
        assert_eq!(c[0].heading, "(summary)");
        assert_eq!(c[0].body, "db: Database notes");
        assert_eq!(c[1].body, "intro");
        assert_eq!(c[2].heading, "A");
        assert_eq!(c[3].heading, "A > B");
        assert_eq!(c[4].heading, "C");
    }

    /// `keywords:` aliases go into the hidden context of every section (never into the
    /// displayed body), so a note is findable by words it never uses itself.
    #[test]
    fn keywords_become_hidden_context() {
        let md = "---\nname: build_cache\ndescription: How the CI cache works\nkeywords: pipeline cache, artifact cache, lockfile\n---\n\n- keyed on the lockfile\n";
        let c = chunk_markdown(md);
        assert_eq!(c[0].heading, "(summary)");
        assert_eq!(c[0].body, "build_cache: How the CI cache works");
        assert_eq!(c[0].ctx, "pipeline cache, artifact cache, lockfile");
        for chunk in &c[1..] {
            assert_eq!(
                chunk.ctx,
                "build_cache: How the CI cache works · pipeline cache, artifact cache, lockfile"
            );
            assert!(!chunk.body.contains("pipeline"), "aliases stay out of the body");
        }

        // An indexed note is found by an alias that appears nowhere in its text.
        let mut fts = crate::fts::Fts::default();
        for chunk in &c {
            fts.insert("/n/p.md", "lab", "build_cache", &chunk.heading, &chunk.ctx, &chunk.body);
        }
        let ph = crate::fts::Phrase {
            term: crate::porter::stem("pipeline"),
            prefix: true,
        };
        assert_eq!(fts.search(&[ph], [4.0, 3.0, 1.0, 1.0], None, 5).len(), c.len());
    }

    #[test]
    fn hashes_in_code_blocks_are_not_headings() {
        let c = chunk_markdown("# Real\n```\n# comment\n```\n");
        assert_eq!(c.len(), 1);
        assert!(c[0].body.contains("# comment"));
    }

    #[test]
    fn long_sections_split_at_bullets() {
        let body: String = (0..40)
            .map(|i| format!("- bullet number {i} with some padding text here\n"))
            .collect();
        let t = Tuning {
            max_chunk: 1200,
            target_chunk: 800,
            ..Tuning::default()
        };
        let c = chunk_markdown_with(&format!("# H\n{body}"), &t);
        assert!(c.len() > 1);
        assert!(c.iter().all(|x| x.body.len() <= t.max_chunk && x.heading == "H"));
    }

    #[test]
    fn queries_drop_stopwords_and_stem() {
        let p = query_phrases("What ports is Grafana running on?", true, true);
        let terms: Vec<&str> = p.iter().map(|x| x.term.as_str()).collect();
        assert_eq!(terms, ["port", "grafana", "run"]);
        assert!(p.iter().all(|x| x.prefix));
        assert_eq!(substring_terms("what is 203.0.113.7?"), ["203.0.113.7"]);
        for id in [
            "203.0.113.7",
            "host.example.net",
            ":8080",
            "db:5432",
            "example.com",
            "me@example.com",
            "1.2.3",
        ] {
            assert!(is_identifier(id), "{id}");
        }
        for w in [
            "build-cache",
            "port",
            "v2",
            "what",
            "7.1",
            "2.2",
            "/mnt/y",
            "snake_case",
            "e.g",
            "x.",
        ] {
            assert!(!is_identifier(w), "{w}");
        }
        assert!(query_phrases("the of is", true, true).is_empty());
    }

    #[test]
    fn focus_snippet_prefers_matching_lines() {
        let body: String = (0..30)
            .map(|i| format!("- filler line number {i} about nothing much\n"))
            .collect::<String>()
            + "- Grafana is on port 3000\n";
        let s = focus_snippet(&body, "what port is grafana on", 200);
        assert!(s.contains("3000"), "{s}");
        // Skipped filler shows as a gap marker before the matching last line.
        assert!(s.contains("…\n- Grafana is on port 3000"), "{s}");
        assert!(s.chars().count() <= 210);
        // Short bodies come back untouched.
        assert_eq!(focus_snippet("short", "x", 200), "short");
    }

    /// When lines match the query equally, the newest dated bullet wins: an appended-to
    /// note's current state is its last bullet, not its first.
    #[test]
    fn focus_snippet_prefers_newer_bullets_on_ties() {
        let pad = "x".repeat(60);
        let body = format!(
            "- 2026-01-05 (bot): staging db is on the primary {pad}\n\
             - 2026-03-02 (bot): staging db moved to host-b {pad}\n\
             - 2026-02-01 (bot): staging db backups nightly {pad}\n"
        );
        let s = focus_snippet(&body, "staging db", 110);
        assert!(s.contains("host-b"), "{s}");
        assert!(!s.contains("primary"), "{s}");
        // More query words still beat recency.
        let s = focus_snippet(&body, "staging db primary", 110);
        assert!(s.contains("primary"), "{s}");
    }

    #[test]
    fn bullet_dates() {
        assert_eq!(bullet_date("- 2026-11-09 (claude): x"), Some("2026-11-09"));
        assert_eq!(bullet_date("  * 2026-11-09: x"), Some("2026-11-09"));
        assert_eq!(bullet_date("- 2026-11-0"), None);
        assert_eq!(bullet_date("2026-11-09: not a bullet"), None);
        assert_eq!(bullet_date("- deployed 2026-11-09"), None);
    }

    /// Every section of a note can show the note's description, found via its summary.
    #[test]
    fn sections_find_their_note_summary() {
        let root = std::env::temp_dir().join(format!("memdex-summary-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("ci-runner.md"),
            "---\nname: ci-runner\ndescription: leaks sockets, fixed with LimitNOFILE\n---\n\n# Diagnosis\nspins at 600% cpu\n\n# Other\nunrelated words\n",
        )
        .unwrap();
        fs::write(root.join("bare.md"), "spins without frontmatter\n").unwrap();
        let mut idx = Index::new(vec![(root.clone(), "home".into())], vec![]).unwrap();
        let hits = idx.search_in("spins cpu", 3, None, Source::Notes).unwrap();
        let diag = hits.iter().find(|h| h.heading == "Diagnosis").unwrap();
        assert_eq!(
            idx.summary_of(diag),
            Some("ci-runner: leaks sockets, fixed with LimitNOFILE")
        );
        let bare = hits.iter().find(|h| h.file == "bare").unwrap();
        assert_eq!(idx.summary_of(bare), None);
        let _ = fs::remove_dir_all(&root);
    }

    /// A hit's header date: its newest dated bullet, else the note file's mtime date.
    #[test]
    fn hit_updated_date() {
        let root = std::env::temp_dir().join(format!("memdex-updated-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("dated.md"),
            "- 2026-01-05 (bot): old\n- 2026-03-02 (bot): new\n- 2026-02-01 (bot): mid\n",
        )
        .unwrap();
        fs::write(root.join("plain.md"), "no timestamps here\n").unwrap();
        let mut idx = Index::new(vec![(root.clone(), "home".into())], vec![]).unwrap();
        let date = |idx: &mut Index, q: &str| {
            let hits = idx.search_in(q, 1, None, Source::Notes).unwrap();
            idx.updated(&hits[0])
        };
        assert_eq!(date(&mut idx, "old new mid").as_deref(), Some("2026-03-02"));
        let mtime = fs::metadata(root.join("plain.md")).unwrap().modified().unwrap();
        assert_eq!(date(&mut idx, "timestamps"), Some(crate::remember::date_of(mtime)));
        let _ = fs::remove_dir_all(&root);
    }

    /// `remember` on a topic whose only note is outside the vault appends to that note.
    #[test]
    fn remember_target_outside_the_vault() {
        let root = std::env::temp_dir().join(format!("memdex-outside-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (vault, a, b) = (root.join("vault"), root.join("a"), root.join("b"));
        for d in [&vault, &a, &b] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(a.join("only-here.md"), "x\n").unwrap();
        fs::write(a.join("both.md"), "x\n").unwrap();
        fs::write(vault.join("both.md"), "x\n").unwrap();
        fs::write(a.join("twice.md"), "x\n").unwrap();
        fs::write(b.join("twice.md"), "x\n").unwrap();
        let dirs = vec![
            (vault.clone(), "shared".into()),
            (a.clone(), "a".into()),
            (b.clone(), "b".into()),
        ];
        let idx = Index::new(dirs, vec![]).unwrap();
        assert_eq!(
            idx.note_outside_vault("only-here", &vault),
            Some(a.join("only-here.md"))
        );
        assert_eq!(
            idx.note_outside_vault("Only-Here", &vault),
            Some(a.join("only-here.md"))
        );
        assert_eq!(idx.note_outside_vault("both", &vault), None, "the vault note wins");
        assert_eq!(
            idx.note_outside_vault("twice", &vault),
            None,
            "ambiguous: use the vault"
        );
        assert_eq!(idx.note_outside_vault("new-topic", &vault), None);
        let _ = fs::remove_dir_all(&root);
    }

    /// Agents address notes the way search prints them (`label/name`), and pass project
    /// labels as `remember` topics; both must land on the existing note, not a new one.
    #[test]
    fn note_refs_and_topics_resolve_to_existing_notes() {
        let root = std::env::temp_dir().join(format!("memdex-refs-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (a, b) = (root.join("a"), root.join("b"));
        fs::create_dir_all(&a).unwrap();
        fs::create_dir_all(&b).unwrap();
        fs::write(a.join("build-cache.md"), "keyed on the lockfile\n").unwrap();
        fs::write(b.join("build-cache.md"), "other copy\n").unwrap();
        fs::write(a.join("db-migrations.md"), "run them in order\n").unwrap();
        let idx = Index::new(
            vec![(a.clone(), "home".into()), (b.clone(), "projects-home-lab".into())],
            vec![],
        )
        .unwrap();

        // `label/name` and `name.md` are accepted; an exact label beats a substring one.
        assert_eq!(
            idx.find_file("home/build-cache", None).unwrap(),
            a.join("build-cache.md")
        );
        assert_eq!(
            idx.find_file("build-cache.md", Some("home")).unwrap(),
            a.join("build-cache.md")
        );
        assert!(
            idx.find_file("build-cache", None)
                .unwrap_err()
                .contains("several projects")
        );
        assert!(idx.find_file("../etc/passwd", None).is_err());
        // A near miss names the candidates.
        let e = idx.find_file("migrations", None).unwrap_err();
        assert!(e.contains("did you mean: home/db-migrations"), "{e}");

        assert_eq!(idx.resolve_topic("home/db-migrations"), "db-migrations");
        assert_eq!(idx.resolve_topic("projects-db-migrations"), "db-migrations");
        assert_eq!(idx.resolve_topic("projects-home-lab-build-cache"), "build-cache");
        assert_eq!(idx.resolve_topic("Build Cache"), "build-cache");
        // A label-looking prefix stays when the rest is not an existing note.
        assert_eq!(idx.resolve_topic("home-assistant"), "home-assistant");
        assert_eq!(
            idx.similar_names("cache-tuning", 3),
            ["home/build-cache", "projects-home-lab/build-cache"]
        );
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn section_read_includes_subsections_only() {
        let dir = std::env::temp_dir().join(format!("memdex-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("n.md");
        fs::write(&p, "# One\na\n## Sub\nb\n# Two\nc\n").unwrap();
        let s = read_file(&p, Some("one")).unwrap();
        assert!(s.contains("a\n") && s.contains("## Sub") && !s.contains("# Two"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn index_finds_words_identifiers_and_picks_up_edits() {
        let root = std::env::temp_dir().join(format!("memdex-idx-{}", std::process::id()));
        let mem = root.join("-x-proj").join("memory");
        fs::create_dir_all(&mem).unwrap();
        fs::write(mem.join("db.md"), "# Database\nPostgres at 203.0.113.7 and .8\n").unwrap();
        let mut idx = Index::new(vec![(mem.clone(), "proj".into())], vec![]).unwrap();
        let top = &idx.search("postgres database", 5, None).unwrap()[0];
        assert_eq!((top.file.as_str(), top.project.as_str()), ("db", "proj"));
        assert_eq!(idx.search("113.7", 5, None).unwrap().len(), 1);
        // mtime granularity: make sure the edit is seen as a change.
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(mem.join("db.md"), "# Database\nnow using sqlite\n").unwrap();
        let f = fs::File::options().append(true).open(mem.join("db.md")).unwrap();
        f.set_modified(SystemTime::now() + std::time::Duration::from_secs(1))
            .unwrap();
        drop(f); // Windows can't delete a directory holding an open file.
        assert!(idx.search("postgres", 5, None).unwrap().is_empty());
        assert_eq!(idx.search("sqlite", 5, None).unwrap().len(), 1);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn weak_match_flags_top_hits_that_barely_match_the_query() {
        let root = std::env::temp_dir().join(format!("memdex-weak-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("grafana.md"),
            "---\nname: grafana\ndescription: dashboards on 192.0.2.9\n---\n\
             # Grafana\nThe grafana dashboard listens on 3000.\n",
        )
        .unwrap();
        fs::write(root.join("plex.md"), "# Plex\nDirect play works from the TV.\n").unwrap();
        let mut idx = Index::new(vec![(root.clone(), "lab".into())], vec![]).unwrap();
        let weak = |idx: &mut Index, q: &str| {
            let hits = idx.search(q, 3, None).unwrap();
            idx.weak_match(q, &hits)
        };
        // One of the four words is in the note the query hits: try again with other words.
        assert!(weak(&mut idx, "why is plex dashboarding missing panels"));
        // Every word is in the note.
        assert!(!weak(&mut idx, "grafana dashboard"));
        // An exact identifier is strong evidence on its own.
        assert!(!weak(&mut idx, "192.0.2.9"));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn excluded_notes_are_invisible_to_search_and_read() {
        let root = std::env::temp_dir().join(format!("memdex-excl-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("work.md"), "secret project plans\n").unwrap();
        fs::write(root.join("home.md"), "home project plans\n").unwrap();
        let mut idx = Index::new(vec![(root.clone(), "lab".into())], vec!["lab/work".into()]).unwrap();
        let hits = idx.search("project plans", 5, None).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].file, "home");
        assert!(idx.find_file("work", None).is_err());
        fs::remove_dir_all(&root).unwrap();
    }
}
