//! Note index benchmarks: startup build, the per-call refresh, ranking alone, a whole
//! `search` call, snippets and the tokenizer.
//!
//! `cargo bench --bench notes` (add `-- --save-baseline before`, then
//! `-- --baseline before` to compare a change against it).

mod common;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use memdex::fts::Fts;
use memdex::index::{Index, Source, Tuning, chunk_markdown_with, focus_snippet, query_phrases, substring_terms};
use memdex::porter;
use std::hint::black_box;

/// Corpus sizes: about this machine's notes today, and ten times that.
const SIZES: [usize; 2] = [200, 2000];

/// A word query, a paraphrase that shares few words with the notes, and an exact
/// identifier (ranked by substring match first).
const QUERIES: [(&str, &str); 3] = [
    ("words", "ci cache key lockfile"),
    ("paraphrase", "why is the build so slow after upgrading"),
    ("identifier", "host1234.example.net"),
];

/// BM25 column weights as the server uses them: name, heading, hidden context, body.
const WEIGHTS: [f64; 4] = [4.0, 3.0, 1.0, 1.0];

/// Startup: list, read, chunk and index every note.
fn build(c: &mut Criterion) {
    let mut g = c.benchmark_group("notes/build");
    g.sample_size(20);
    for n in SIZES {
        let corpus = common::notes(n);
        g.throughput(Throughput::Elements(n as u64));
        g.bench_with_input(BenchmarkId::from_parameter(n), &corpus, |b, corpus| {
            b.iter(|| Index::new(corpus.dirs.clone(), vec![]).unwrap());
        });
    }
    g.finish();
}

/// What every call pays before it ranks anything: list the note dirs and stat every note
/// to find what changed (here: nothing). Measured at ~90% of a search call's time.
fn refresh_unchanged(c: &mut Criterion) {
    let mut g = c.benchmark_group("notes/refresh_unchanged");
    for n in SIZES {
        let corpus = common::notes(n);
        let mut idx = Index::new(corpus.dirs.clone(), vec![]).unwrap();
        g.throughput(Throughput::Elements(n as u64));
        g.bench_function(BenchmarkId::from_parameter(n), |b| {
            b.iter(|| assert_eq!(idx.refresh().unwrap(), 0));
        });
    }
    g.finish();
}

/// One `search` tool call as the server runs it: refresh, rank, cap per note, top 3.
fn search(c: &mut Criterion) {
    let mut g = c.benchmark_group("notes/search");
    for n in SIZES {
        let corpus = common::notes(n);
        let mut idx = Index::new(corpus.dirs.clone(), vec![]).unwrap();
        for (kind, q) in QUERIES {
            assert!(!idx.search_in(q, 3, None, Source::Notes).unwrap().is_empty(), "{q}");
            g.bench_function(BenchmarkId::new(kind, n), |b| {
                b.iter(|| idx.search_in(black_box(q), 3, None, Source::Notes).unwrap());
            });
        }
    }
    g.finish();
}

/// Ranking alone, without the filesystem: BM25 over the word index, and the substring
/// scan used for identifiers.
fn rank(c: &mut Criterion) {
    let mut g = c.benchmark_group("notes/rank");
    for n in SIZES {
        let tune = Tuning::default();
        let mut fts = Fts::default();
        for i in 0..n {
            let file = format!("note-{i}");
            for ch in chunk_markdown_with(&common::note_text(i), &tune) {
                fts.insert(&file, "project", &file, &ch.heading, &ch.ctx, &ch.body);
            }
        }
        fts.commit();
        for (kind, q) in QUERIES {
            let phrases = query_phrases(q, true, true);
            g.bench_function(BenchmarkId::new(format!("bm25/{kind}"), n), |b| {
                b.iter(|| fts.search(black_box(&phrases), WEIGHTS, None, 40));
            });
        }
        let terms = substring_terms("host1234.example.net");
        g.bench_function(BenchmarkId::new("substring/identifier", n), |b| {
            b.iter(|| fts.substring(black_box(&terms), None, 40));
        });
    }
    g.finish();
}

/// Query-focused snippet (the 1200-char excerpt each hit shows) of a ~3.5 KB section, near
/// the 4000-char cap on a section's size.
fn snippet(c: &mut Criterion) {
    let body: String = (0..2).map(common::note_text).collect();
    let mut g = c.benchmark_group("notes/snippet");
    g.throughput(Throughput::Bytes(body.len() as u64));
    for (kind, q) in QUERIES {
        g.bench_function(kind, |b| b.iter(|| focus_snippet(black_box(&body), q, 1200)));
    }
    g.finish();
}

/// unicode61 tokenizer + Porter stemmer over one note.
fn tokenize(c: &mut Criterion) {
    let text = common::note_text(7);
    let mut g = c.benchmark_group("notes/tokenize");
    g.throughput(Throughput::Bytes(text.len() as u64));
    g.bench_function("note", |b| b.iter(|| porter::tokens(black_box(&text))));
    g.finish();
}

criterion_group!(benches, build, refresh_unchanged, search, rank, snippet, tokenize);
criterion_main!(benches);
