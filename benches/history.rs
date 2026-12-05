//! Transcript ("history") index benchmarks: the build on a session's first history
//! search, the per-call refresh, and ranking.
//!
//! The build reads files through the page cache, so it measures the warm case; the
//! first search after a reboot is bounded by disk speed instead.
//!
//! `cargo bench --bench history`

mod common;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use memdex::index::query_phrases;
use memdex::transcripts::Transcripts;
use std::hint::black_box;

/// 60 sessions of 40 exchanges with ~20 KB of tool output each: ~50 MB, ~2,400 exchanges,
/// about a tenth of a busy month of Claude Code transcripts.
const FILES: usize = 60;
const EXCHANGES: usize = 40;
const NOISE: usize = 20_000;

fn built(corpus: &common::Corpus) -> Transcripts {
    let mut t = Transcripts::default();
    t.refresh(&corpus.dirs);
    assert_eq!(t.exchanges(), FILES * EXCHANGES);
    t
}

/// Cold build: scan every file, keep only the conversation, index it.
fn build(c: &mut Criterion) {
    let corpus = common::transcripts(FILES, EXCHANGES, NOISE);
    let mut g = c.benchmark_group("history/build");
    g.sample_size(10);
    g.throughput(Throughput::Bytes(corpus.bytes));
    g.bench_function("cold", |b| b.iter(|| built(&corpus)));
    g.finish();
}

/// Per-call cost when no transcript changed: list the project dirs, stat every file.
fn refresh_unchanged(c: &mut Criterion) {
    let corpus = common::transcripts(FILES, EXCHANGES, NOISE);
    let mut t = built(&corpus);
    c.bench_function("history/refresh_unchanged", |b| {
        b.iter(|| t.refresh(black_box(&corpus.dirs)))
    });
}

/// BM25 over the exchanges.
fn rank(c: &mut Criterion) {
    let corpus = common::transcripts(FILES, EXCHANGES, NOISE);
    let t = built(&corpus);
    let phrases = query_phrases("why does the build cache miss after a deploy", true, true);
    c.bench_function("history/rank", |b| {
        b.iter(|| t.search(black_box(&phrases), [4.0, 3.0, 1.0, 1.0], None, 40))
    });
}

criterion_group!(benches, build, refresh_unchanged, rank);
criterion_main!(benches);
