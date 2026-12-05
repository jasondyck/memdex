//! In-memory full-text index replacing SQLite FTS5. Reproduces what memdex used:
//! - a word index (Porter-stemmed unicode61 tokens) over four weighted columns
//!   (note name, heading, hidden context, body), ranked with FTS5's exact BM25
//!   (k1 = 1.2, b = 0.75, per-column weights, idf floor 1e-6);
//! - prefix terms (`"stem"*`), OR-ed phrases;
//! - a substring search ranked like FTS5's trigram tokenizer (for IPs, hostnames).

use crate::porter::token_spans;
use memchr::memmem;
use std::collections::HashMap;

const K1: f64 = 1.2;
const B: f64 = 0.75;
pub const COLS: usize = 4;

pub struct Doc {
    pub project: String,
    pub file: String,
    pub heading: String,
    pub body: String,
    /// Total tokens across the four indexed columns (FTS5's per-row size).
    len: u32,
    /// Trigram count of the body (the trigram table's per-row size).
    tri_len: u32,
    /// The section's term ids, sorted and delta-encoded as LEB128, for removal.
    terms: Vec<u8>,
}

/// Compact layout: each term string is stored once (`vocab`), postings are packed
/// `(doc slot, per-column counts)` vectors, and bodies are kept once (substring
/// search compares case-insensitively in place).
#[derive(Default)]
pub struct Fts {
    /// Slot = id - 1; removed sections leave `None` so ids stay stable.
    docs: Vec<Option<Doc>>,
    live: usize,
    by_path: HashMap<String, Vec<u32>>,
    /// All term strings, concatenated in id order (one allocation, cheap compares).
    term_buf: String,
    /// (start, len) of each term in `term_buf`, indexed by term id.
    term_at: Vec<(u32, u32)>,
    /// Term → id interning table (open addressing): (hash tag, id + 1), 0 is empty.
    slots: Vec<(u8, u32)>,
    /// Term ids ordered by term, for prefix phrases. Covers ids `0..sorted`.
    order: Vec<u32>,
    sorted: usize,
    post: Vec<Vec<(u32, [u16; COLS])>>,
    /// Per-column counts for the section being inserted, indexed by term id.
    acc: Vec<[u16; COLS]>,
    /// The slot those counts belong to (`u32::MAX` when empty).
    acc_slot: Vec<u32>,
    /// Scratch for `insert` (the notes path), reused between sections so a section costs
    /// no allocation beyond the term ids it stores: stemmed tokens in one arena, with their
    /// (start, len) spans per column, and the encoded term ids of the section.
    arena: String,
    spans: [Vec<(u32, u32)>; COLS],
    enc: Vec<u8>,
    total_len: u64,
    total_tri: u64,
}

/// A section's text as indexable terms: the stemmed tokens of the four columns in one
/// arena with their spans, and the token count. `analyze` builds this without touching
/// the index, so the expensive half of `insert` can run on another thread.
pub struct Section {
    arena: String,
    spans: [Vec<(u32, u32)>; COLS],
    len: u32,
}

impl Section {
    /// Tokenize the four columns (`file`, `heading`, `ctx`, `body`).
    pub fn analyze(file: &str, heading: &str, ctx: &str, body: &str) -> Section {
        let mut arena = String::new();
        let mut spans: [Vec<(u32, u32)>; COLS] = Default::default();
        let len = tokenize(file, heading, ctx, body, &mut arena, &mut spans);
        Section { arena, spans, len }
    }
}

/// Append the stemmed tokens of the four columns to `arena`/`spans` (reused, cleared
/// first) and return the total token count.
fn tokenize(
    file: &str,
    heading: &str,
    ctx: &str,
    body: &str,
    arena: &mut String,
    spans: &mut [Vec<(u32, u32)>; COLS],
) -> u32 {
    arena.clear();
    let mut len = 0u32;
    for (c, text) in [file, heading, ctx, body].into_iter().enumerate() {
        spans[c].clear();
        spans[c].reserve(text.len() / 6 + 8);
        token_spans(text, arena, &mut spans[c]);
        len += spans[c].len() as u32;
    }
    len
}

/// FxHash-style term hash (fast, and std-only).
fn term_hash(s: &str) -> u64 {
    const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;
    let mut h = 0u64;
    let mut rest = s.as_bytes();
    while let Some((chunk, tail)) = rest.split_first_chunk::<8>() {
        h = (h.rotate_left(5) ^ u64::from_le_bytes(*chunk)).wrapping_mul(SEED);
        rest = tail;
    }
    let mut pad = [0u8; 8];
    pad[..rest.len()].copy_from_slice(rest);
    h = (h.rotate_left(5) ^ u64::from_le_bytes(pad)).wrapping_mul(SEED);
    (h ^ s.len() as u64).wrapping_mul(SEED)
}

/// One query phrase: a stemmed token, optionally a prefix.
pub struct Phrase {
    pub term: String,
    pub prefix: bool,
}

fn idf(n_rows: usize, n_hit: usize) -> f64 {
    let v = ((n_rows as f64 - n_hit as f64 + 0.5) / (n_hit as f64 + 0.5)).ln();
    if v <= 0.0 { 1e-6 } else { v }
}

fn bm25_term(freq: f64, doc_len: f64, avgdl: f64) -> f64 {
    freq * (K1 + 1.0) / (freq + K1 * (1.0 - B + B * doc_len / avgdl))
}

fn project_ok(doc: &Doc, project: Option<&str>) -> bool {
    project.is_none_or(|p| doc.project.to_lowercase().contains(&p.to_lowercase()))
}

impl Fts {
    /// Index one section; returns its id (stable until its file changes).
    pub fn insert(&mut self, path: &str, project: &str, file: &str, heading: &str, ctx: &str, body: &str) -> i64 {
        let mut arena = std::mem::take(&mut self.arena);
        let mut spans = std::mem::take(&mut self.spans);
        let len = tokenize(file, heading, ctx, body, &mut arena, &mut spans);
        let section = Section { arena, spans, len };
        let id = self.insert_section(path, project, file, heading, body, &section);
        self.arena = section.arena;
        self.spans = section.spans;
        id
    }

    /// Index a section whose text was already analyzed (possibly on another thread).
    pub fn insert_section(
        &mut self,
        path: &str,
        project: &str,
        file: &str,
        heading: &str,
        body: &str,
        s: &Section,
    ) -> i64 {
        let Section { arena, spans, len } = s;
        let len = *len;
        let slot = self.docs.len() as u32;
        let mut terms: Vec<u32> = Vec::with_capacity(len as usize);
        for (c, col) in spans.iter().enumerate() {
            for &(start, len) in col {
                let t = &arena[start as usize..(start + len) as usize];
                let tid = self.intern(t);
                if self.acc_slot[tid as usize] != slot {
                    self.acc_slot[tid as usize] = slot;
                    self.acc[tid as usize] = [0; COLS];
                    terms.push(tid);
                }
                let e = &mut self.acc[tid as usize][c];
                *e = e.saturating_add(1);
            }
        }
        for &tid in &terms {
            // Slots only grow, so each posting list stays sorted by slot.
            self.post[tid as usize].push((slot, self.acc[tid as usize]));
        }
        // Term ids are only needed to remove the section again, so sort and
        // delta-encode them (about 1.2 bytes per id instead of 4).
        let mut enc = std::mem::take(&mut self.enc);
        enc.clear();
        terms.sort_unstable();
        let mut prev = 0u32;
        for &id in &terms {
            let mut delta = id - prev;
            prev = id;
            while delta >= 0x80 {
                enc.push((delta as u8) | 0x80);
                delta >>= 7;
            }
            enc.push(delta as u8);
        }
        let terms = enc.clone();
        self.enc = enc;
        // Trigrams are counted per Unicode scalar (chars), like SQLite's tokenizer.
        let tri_len = body
            .as_bytes()
            .iter()
            .filter(|b| (*b & 0xC0) != 0x80)
            .count()
            .saturating_sub(2) as u32;
        self.total_len += len as u64;
        self.total_tri += tri_len as u64;
        self.by_path.entry(path.to_string()).or_default().push(slot);
        self.docs.push(Some(Doc {
            project: project.into(),
            file: file.into(),
            heading: heading.into(),
            body: body.into(),
            len,
            tri_len,
            terms,
        }));
        self.live += 1;
        slot as i64 + 1
    }

    fn term(&self, id: u32) -> &str {
        let (start, len) = self.term_at[id as usize];
        &self.term_buf[start as usize..(start + len) as usize]
    }

    /// Term id for `t`, interning it (with a fresh posting list) if it is new.
    fn intern(&mut self, t: &str) -> u32 {
        let hash = term_hash(t);
        let tag = (hash >> 56) as u8;
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut i = hash as usize & mask;
            loop {
                let (slot_tag, s) = self.slots[i];
                if s == 0 {
                    break;
                }
                let id = s - 1;
                if slot_tag == tag && self.term(id) == t {
                    return id;
                }
                i = (i + 1) & mask;
            }
        }
        let id = self.term_at.len() as u32;
        self.term_at.push((self.term_buf.len() as u32, t.len() as u32));
        self.term_buf.push_str(t);
        self.post.push(Vec::new());
        self.acc.push([0; COLS]);
        self.acc_slot.push(u32::MAX);
        if self.term_at.len() * 2 > self.slots.len() {
            self.rehash();
        } else {
            self.place(id, hash);
        }
        id
    }

    fn place(&mut self, id: u32, hash: u64) {
        let mask = self.slots.len() - 1;
        let mut i = hash as usize & mask;
        while self.slots[i].1 != 0 {
            i = (i + 1) & mask;
        }
        self.slots[i] = ((hash >> 56) as u8, id + 1);
    }

    fn rehash(&mut self) {
        let cap = (self.term_at.len() * 2).next_power_of_two().max(16);
        self.slots.clear();
        self.slots.resize(cap, (0, 0));
        for id in 0..self.term_at.len() as u32 {
            let hash = term_hash(self.term(id));
            self.place(id, hash);
        }
    }

    /// Sort newly interned terms into the prefix order (see `matches`).
    pub fn commit(&mut self) {
        let n = self.term_at.len();
        if self.sorted == n {
            return;
        }
        let mut tail: Vec<u32> = (self.sorted as u32..n as u32).collect();
        tail.sort_unstable_by(|a, b| self.term(*a).cmp(self.term(*b)));
        let mut order = Vec::with_capacity(n);
        let (mut i, mut j) = (0, 0);
        while i < self.order.len() && j < tail.len() {
            if self.term(self.order[i]) <= self.term(tail[j]) {
                order.push(self.order[i]);
                i += 1;
            } else {
                order.push(tail[j]);
                j += 1;
            }
        }
        order.extend_from_slice(&self.order[i..]);
        order.extend_from_slice(&tail[j..]);
        self.order = order;
        self.sorted = n;
    }

    /// Call `f` with each term id of a section, decoding the stored deltas.
    fn for_each_doc_term(bytes: &[u8], mut f: impl FnMut(u32)) {
        let (mut prev, mut cur, mut shift) = (0u32, 0u32, 0u32);
        for &b in bytes {
            cur |= ((b & 0x7f) as u32) << shift;
            if b & 0x80 == 0 {
                prev += cur;
                f(prev);
                cur = 0;
                shift = 0;
            } else {
                shift += 7;
            }
        }
    }

    pub fn remove_path(&mut self, path: &str) {
        for slot in self.by_path.remove(path).unwrap_or_default() {
            let Some(doc) = self.docs[slot as usize].take() else {
                continue;
            };
            Self::for_each_doc_term(&doc.terms, |tid| {
                let p = &mut self.post[tid as usize];
                if let Ok(i) = p.binary_search_by_key(&slot, |(s, _)| *s) {
                    p.remove(i);
                }
            });
            self.total_len -= doc.len as u64;
            self.total_tri -= doc.tri_len as u64;
            self.live -= 1;
        }
    }

    /// Remove one section (used to replace a transcript's still-growing last exchange).
    pub fn remove_id(&mut self, id: i64) {
        let Ok(slot) = u32::try_from(id - 1) else { return };
        let Some(doc) = self.docs.get_mut(slot as usize).and_then(Option::take) else {
            return;
        };
        Self::for_each_doc_term(&doc.terms, |tid| {
            let p = &mut self.post[tid as usize];
            if let Ok(i) = p.binary_search_by_key(&slot, |(s, _)| *s) {
                p.remove(i);
            }
        });
        for slots in self.by_path.values_mut() {
            slots.retain(|s| *s != slot);
        }
        self.total_len -= doc.len as u64;
        self.total_tri -= doc.tri_len as u64;
        self.live -= 1;
    }

    /// Distinct source files with at least one live section.
    pub fn path_count(&self) -> usize {
        self.by_path.values().filter(|v| !v.is_empty()).count()
    }

    /// Live (not removed) sections.
    pub fn len(&self) -> usize {
        self.live
    }

    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    pub fn get(&self, id: i64) -> Option<&Doc> {
        let slot = usize::try_from(id - 1).ok()?;
        self.docs.get(slot)?.as_ref()
    }

    fn lookup(&self, t: &str, hash: u64) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        let tag = (hash >> 56) as u8;
        let mask = self.slots.len() - 1;
        let mut i = hash as usize & mask;
        loop {
            let (slot_tag, s) = self.slots[i];
            if s == 0 {
                return None;
            }
            let id = s - 1;
            if slot_tag == tag && self.term(id) == t {
                return Some(id);
            }
            i = (i + 1) & mask;
        }
    }

    fn doc(&self, slot: u32) -> &Doc {
        self.docs[slot as usize].as_ref().expect("posting points at a live doc")
    }

    /// Add one term's postings into `counts`, recording slots it newly touched.
    fn gather(post: &[(u32, [u16; COLS])], counts: &mut [[u32; COLS]], hits: &mut Vec<u32>) {
        for (slot, c) in post {
            let e = &mut counts[*slot as usize];
            if *e == [0; COLS] {
                hits.push(*slot);
            }
            for i in 0..COLS {
                e[i] += c[i] as u32;
            }
        }
    }

    /// Call `f` with every term id `ph` matches (a prefix expands over the sorted
    /// term order, plus whatever was interned since the last `commit`).
    fn for_each_term(&self, ph: &Phrase, mut f: impl FnMut(u32)) {
        if ph.prefix {
            let lo = self.order.partition_point(|&id| self.term(id) < ph.term.as_str());
            for &tid in &self.order[lo..] {
                if !self.term(tid).starts_with(&ph.term) {
                    break;
                }
                f(tid);
            }
            // Terms interned since the last `commit` are not in `order` yet.
            for tid in self.sorted..self.term_at.len() {
                if self.term(tid as u32).starts_with(&ph.term) {
                    f(tid as u32);
                }
            }
        } else if let Some(tid) = self.lookup(&ph.term, term_hash(&ph.term)) {
            f(tid);
        }
    }

    /// Best `limit` slots of a scored list, ties by id.
    fn rank(&self, mut v: Vec<(u32, f64)>, project: Option<&str>, limit: usize) -> Vec<i64> {
        if project.is_some() {
            v.retain(|(s, _)| project_ok(self.doc(*s), project));
        }
        let cmp = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if v.len() > limit {
            // The comparator is a total order (slots are unique), so a partial
            // select yields exactly the same set as a full sort.
            v.select_nth_unstable_by(limit, cmp);
            v.truncate(limit);
        }
        v.sort_unstable_by(cmp);
        v.into_iter().map(|(s, _)| s as i64 + 1).collect()
    }

    /// FTS5 `bm25(weights…)` over OR-ed phrases: best first, ties by id.
    pub fn search(&self, phrases: &[Phrase], w: [f64; COLS], project: Option<&str>, limit: usize) -> Vec<i64> {
        let n = self.live;
        if n == 0 || phrases.is_empty() {
            return vec![];
        }
        let avgdl = self.total_len as f64 / n as f64;
        // Dense per-slot accumulators: a query touches most slots, and hashing
        // a few thousand of them costs more than zeroing these vectors.
        let mut counts = vec![[0u32; COLS]; self.docs.len()];
        let mut score = vec![0f64; self.docs.len()];
        let mut hits: Vec<u32> = Vec::new();
        let mut ranked: Vec<u32> = Vec::new();
        for ph in phrases {
            hits.clear();
            self.for_each_term(ph, |tid| Self::gather(&self.post[tid as usize], &mut counts, &mut hits));
            let idf = idf(n, hits.len());
            for &slot in &hits {
                // bm25_term is > 0, so a slot scores only after its first phrase.
                if score[slot as usize] == 0.0 {
                    ranked.push(slot);
                }
                let c = &mut counts[slot as usize];
                let freq: f64 = (0..COLS).map(|i| w[i] * c[i] as f64).sum();
                *c = [0; COLS];
                score[slot as usize] += idf * bm25_term(freq, self.doc(slot).len as f64, avgdl);
            }
        }
        let v = ranked.iter().map(|&s| (s, score[s as usize])).collect();
        self.rank(v, project, limit)
    }

    /// Case-insensitive substring search over bodies, ranked like an FTS5
    /// trigram table: each term is a phrase whose frequency is its number of
    /// (overlapping) occurrences; row size = trigram count.
    pub fn substring(&self, terms: &[String], project: Option<&str>, limit: usize) -> Vec<i64> {
        let n = self.live;
        if n == 0 {
            return vec![];
        }
        let avgdl = self.total_tri as f64 / n as f64;
        let terms: Vec<String> = terms
            .iter()
            .map(|t| t.to_lowercase())
            .filter(|t| t.chars().count() >= 3)
            .collect();
        if terms.is_empty() {
            return vec![];
        }
        // One lower-cased copy of each body serves every term, and memmem's SIMD scan
        // then finds the occurrences (see `CiCounters`); the copy is the cheap part.
        let mut counters = CiCounters::new(&terms);
        let mut count = vec![0u32; terms.len()];
        let mut per_term: Vec<Vec<(u32, u32)>> = terms.iter().map(|_| Vec::new()).collect();
        for (slot, doc) in self.docs.iter().enumerate() {
            let Some(doc) = doc else { continue };
            counters.counts(&doc.body, &mut count);
            for (hits, c) in per_term.iter_mut().zip(&count) {
                if *c > 0 {
                    hits.push((slot as u32, *c));
                }
            }
        }
        let mut score = vec![0f64; self.docs.len()];
        let mut ranked: Vec<u32> = Vec::new();
        for hits in &per_term {
            let idf = idf(n, hits.len());
            for &(slot, c) in hits {
                // bm25_term is > 0, so a slot scores only after its first phrase.
                if score[slot as usize] == 0.0 {
                    ranked.push(slot);
                }
                score[slot as usize] += idf * bm25_term(c as f64, self.doc(slot).tri_len as f64, avgdl);
            }
        }
        let v = ranked.iter().map(|&s| (s, score[s as usize])).collect();
        self.rank(v, project, limit)
    }
}

/// Case-insensitive, overlapping occurrence counts for a query's substring terms.
///
/// Bodies are scanned in full for every identifier query (and for the substring
/// fallback), so each body is lower-cased once into a scratch buffer and searched with
/// `memmem`'s SIMD scan: folding in place and comparing windows byte by byte costs
/// roughly three times as much, and the one copy is shared by all terms of the query.
struct CiCounters<'a> {
    /// One searcher per term, over the already lower-cased term bytes.
    finders: Vec<memmem::Finder<'a>>,
    /// Every term is ASCII, so the bodies only need ASCII case folding.
    ascii: bool,
    /// The lower-cased body, reused between bodies.
    buf: Vec<u8>,
    /// The rare full-Unicode path (`str::to_lowercase`, which knows about final sigma).
    lower: String,
}

impl<'a> CiCounters<'a> {
    fn new(terms: &'a [String]) -> Self {
        CiCounters {
            finders: terms.iter().map(|t| memmem::Finder::new(t.as_bytes())).collect(),
            ascii: terms.iter().all(|t| t.is_ascii()),
            buf: Vec::new(),
            lower: String::new(),
        }
    }

    /// Overlapping occurrences of each term in `body`, into `out` (one slot per term).
    fn counts(&mut self, body: &str, out: &mut [u32]) {
        let hay: &[u8] = if self.ascii {
            self.buf.clear();
            self.buf.extend(body.bytes().map(|b| b.to_ascii_lowercase()));
            &self.buf
        } else {
            self.lower.clear();
            self.lower.push_str(&body.to_lowercase());
            self.lower.as_bytes()
        };
        for (out, finder) in out.iter_mut().zip(&self.finders) {
            *out = count_in_lower(hay, finder);
        }
    }
}

/// Overlapping occurrences of `finder`'s pattern in `hay`.
fn count_in_lower(hay: &[u8], finder: &memmem::Finder<'_>) -> u32 {
    let mut n = 0;
    let mut i = 0;
    while let Some(at) = finder.find(&hay[i..]) {
        n += 1;
        // One byte, not one match, so occurrences inside occurrences count too.
        i += at + 1;
    }
    n
}

/// The counter the tests check against the naive window scan.
#[cfg(test)]
fn count_ci(hay: &str, needle: &str) -> usize {
    let terms = [needle.to_string()];
    let mut counters = CiCounters::new(&terms);
    let mut out = [0u32; 1];
    counters.counts(hay, &mut out);
    out[0] as usize
}

#[cfg(test)]
fn count_overlapping(hay: &str, needle: &str) -> usize {
    let mut n = 0;
    let mut start = 0;
    while let Some(i) = hay[start..].find(needle) {
        n += 1;
        start += i + hay[start + i..].chars().next().map_or(1, char::len_utf8);
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ph(t: &str, prefix: bool) -> Phrase {
        Phrase { term: t.into(), prefix }
    }

    #[test]
    fn ranks_prefix_and_removes() {
        let mut f = Fts::default();
        let a = f.insert(
            "/n/a.md",
            "p",
            "build-cache",
            "",
            "",
            "the ci cache is keyed on the lockfile",
        );
        let b = f.insert(
            "/n/b.md",
            "p",
            "db",
            "",
            "",
            "migrations run before deploy; running jobs wait",
        );
        assert_eq!(f.search(&[ph("cach", true)], [4.0, 3.0, 1.0, 1.0], None, 5), vec![a]);
        assert_eq!(f.search(&[ph("run", true)], [4.0, 3.0, 1.0, 1.0], None, 5), vec![b]);
        assert_eq!(f.substring(&["LOCKFILE".into()], None, 5), vec![a]);
        let c = f.insert("/n/c.md", "p", "c", "", "", "lockfile notes");
        f.remove_id(c);
        assert_eq!(f.substring(&["lockfile".into()], None, 5), vec![a]);
        f.remove_path("/n/a.md");
        assert!(f.search(&[ph("cach", true)], [4.0, 3.0, 1.0, 1.0], None, 5).is_empty());
        assert!(f.get(a).is_none());
    }

    /// The straightforward scoring loop the dense version replaces, used as the
    /// reference: per-phrase HashMap of column counts, then a HashMap of scores.
    fn search_ref(f: &Fts, phrases: &[Phrase], w: [f64; COLS], project: Option<&str>, limit: usize) -> Vec<i64> {
        let n = f.live;
        if n == 0 || phrases.is_empty() {
            return vec![];
        }
        let avgdl = f.total_len as f64 / n as f64;
        let mut score: HashMap<u32, f64> = HashMap::new();
        for ph in phrases {
            let mut m: HashMap<u32, [u32; COLS]> = HashMap::new();
            let mut add = |tid: u32| {
                for (slot, c) in &f.post[tid as usize] {
                    let e = m.entry(*slot).or_default();
                    for i in 0..COLS {
                        e[i] += c[i] as u32;
                    }
                }
            };
            // Term enumeration is shared with `search`; only the accumulation
            // (per-phrase HashMap, then a HashMap of scores) is the old shape.
            f.for_each_term(ph, &mut add);
            let idf = idf(n, m.len());
            for (slot, c) in m {
                let freq: f64 = (0..COLS).map(|i| w[i] * c[i] as f64).sum();
                *score.entry(slot).or_default() += idf * bm25_term(freq, f.doc(slot).len as f64, avgdl);
            }
        }
        let mut v: Vec<(u32, f64)> = score
            .into_iter()
            .filter(|(s, _)| project_ok(f.doc(*s), project))
            .collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v.into_iter().take(limit).map(|(s, _)| s as i64 + 1).collect()
    }

    #[test]
    fn dense_scoring_matches_the_reference() {
        let mut f = Fts::default();
        let texts = [
            ("note-a", "cache", "the ci cache is keyed on the lockfile"),
            ("note-b", "db", "migrations run before deploy; cache warms after"),
            ("note-c", "deploy", "deploy the cache and db together, then cache again"),
            ("note-d", "cache", "cache cache cache"),
        ];
        for (file, heading, body) in texts {
            f.insert("/n/x.md", "p", file, heading, "cache: a place to keep things", body);
        }
        for q in [
            "cache",
            "cach",
            "caching deploy",
            "db migrations",
            "zzz",
            "cache db deploy",
        ] {
            for prefix in [true, false] {
                for limit in [1, 3, 40] {
                    let phrases: Vec<Phrase> = q
                        .split_whitespace()
                        .map(|t| ph(&crate::porter::stem(t), prefix))
                        .collect();
                    let w = [4.0, 3.0, 1.0, 1.0];
                    assert_eq!(
                        f.search(&phrases, w, None, limit),
                        search_ref(&f, &phrases, w, None, limit),
                        "{q} prefix={prefix} limit={limit}"
                    );
                }
            }
        }
    }

    /// The scan `count_ascii_ci` replaces: every window compared case-insensitively.
    fn count_ci_naive(hay: &str, needle: &str) -> usize {
        let (h, n) = (hay.as_bytes(), needle.as_bytes());
        if n.is_empty() || h.len() < n.len() {
            return 0;
        }
        h.windows(n.len()).filter(|w| w.eq_ignore_ascii_case(n)).count()
    }

    #[test]
    fn ascii_count_matches_the_window_scan() {
        let hays = [
            "",
            "a",
            "aaaa",
            "Build CACHE, cache",
            "192.0.2.135, 192.0.2.136 and 192.0.2.1360",
            "x1 1x 11 1",
            "aaaaaaaabbbbbbbbccccccccaaaa",
            "Résumé RÉSUMÉ café",
            "\u{11}1 \u{1}1 1",
            "the cat sat on the mat",
        ];
        // ASCII needles only: non-ASCII ones lower-case the hay (see overlapping_counts).
        let needles = [
            "a",
            "aa",
            "cache",
            "1",
            "11",
            "2.13",
            "192.0.2.136",
            "a1",
            "the cat",
            "%",
        ];
        for h in hays {
            for n in needles {
                assert_eq!(count_ci(h, n), count_ci_naive(h, n), "{h:?} {n:?}");
            }
        }
    }

    #[test]
    fn overlapping_counts() {
        assert_eq!(count_overlapping("aaaa", "aa"), 3);
        assert_eq!(count_overlapping("x192.0.2.53y", "2.53"), 1);
        assert_eq!(count_ci("Build CACHE, cache", "cache"), 2);
        assert_eq!(count_ci("Résumé RÉSUMÉ", "résumé"), 2);
    }
}
