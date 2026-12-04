#!/bin/bash
# Build memdex with profile-guided optimisation (PGO).
#
#   packaging/pgo-build.sh [TARGET] [WORK_DIR]
#
# PGO is a two-stage build: an instrumented binary records how often every branch
# is taken while it runs a training workload, and the final build lays the code
# out for that profile (hot paths inline and next to each other, cold paths out
# of line). Measured on x86_64-unknown-linux-gnu: the index build gets ~6% faster
# (4500 notes: 551 -> 518 ms) and query latency, RSS and history are unchanged.
#
# The training workload is generated from bench/example (fictional notes that
# ship with the repo) plus a synthetic transcript directory, so no private data
# is needed and the profile is regenerated from the current source every time —
# there is no stale profile data in the repo. It runs both workloads the release
# is judged on: a fresh index build over 4500 notes (with a few queries), and
# cold transcript scans with a query.
#
# Requirements: the `llvm-tools-preview` rustup component (installed here if
# missing) and a runner that can *execute* the instrumented binary. Build
# natively, as the release workflow does (each target on its own runner): a
# cross-compiled profile cannot be trained, and applying a foreign profile will
# only match the functions whose names and control flow agree.
#
# The final binary lands in target/$TARGET/release/ (memdex.exe on Windows),
# the same path `cargo build --release --target "$TARGET"` writes, so the
# packaging steps are unchanged. Extra cargo flags (e.g. `--locked`, as the
# release workflow uses) go in PGO_CARGO_ARGS.
set -euo pipefail

cd "$(dirname "$0")/.."
HOST=$(rustc -vV | sed -n 's/^host: //p')
TARGET=${1:-$HOST}
WORK=${2:-target/pgo}
LLVM_PROFDATA="$(rustc --print sysroot)/lib/rustlib/$HOST/bin/llvm-profdata"
case "$WORK" in /*) ;; *) WORK="$PWD/$WORK" ;; esac
# shellcheck disable=SC2086  # intentional word splitting: cargo flags, e.g. --locked
EXTRA=${PGO_CARGO_ARGS:-}
BIN="target/$TARGET/release/memdex"
case "$TARGET" in *windows*) BIN="$BIN.exe" ;; esac

if [ ! -x "$LLVM_PROFDATA" ]; then
  echo "pgo: installing llvm-tools-preview (for llvm-profdata)"
  rustup component add llvm-tools-preview
fi

# rustc and the profile runtime want native paths; git-bash needs cygpath for them.
winpath() { if command -v cygpath > /dev/null 2>&1; then cygpath -w "$1"; else printf '%s' "$1"; fi; }

CORPUS="$WORK/corpus"
SMALL="$WORK/corpus90"
THOME="$WORK/home"
PROFILES="$WORK/profiles"
mkdir -p "$CORPUS" "$SMALL" "$PROFILES" "$THOME/.claude/projects/-pgo-proj"

echo "pgo: generating the training corpus in $WORK"
for i in $(seq 1 750); do
  for f in bench/example/notes/*.md; do
    name=$(basename "$f" .md)
    if [ "$i" = 1 ]; then
      cp "$f" "$CORPUS/$name.md"
      cp "$f" "$SMALL/$name.md"
    else
      cp "$f" "$CORPUS/$name-c$i.md"
    fi
  done
done
# Two fictional exchanges per prompt so the transcript scanner, the incremental
# insert and the history query path are all exercised; no real data.
for f in $(seq 1 60); do
  t="$THOME/.claude/projects/-pgo-proj/$(printf '%04x' "$f")-session.jsonl"
  : > "$t"
  for i in $(seq 1 12); do
    printf '{"type":"user","timestamp":"2026-01-02T03:04:05Z","message":{"role":"user","content":"question %s from session %s about the build cache, migrations and the deploy checklist"}}\n' "$i" "$f" >> "$t"
    printf '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"answer %s from session %s: the cache is keyed on the lockfile hash and stale entries cause link errors, so clear it after a toolchain bump; migrations run before deploy and tags look like vMAJOR.MINOR.PATCH"}]}}\n' "$i" "$f" >> "$t"
    printf '{"type":"user","message":{"role":"user","content":[{"type":"tool_result","content":"tool output that is not indexed"}]}}\n' >> "$t"
  done
done

echo "pgo: stage 1/3 — instrumented build ($TARGET)"
RUSTFLAGS="-Cprofile-generate=$(winpath "$PROFILES")" cargo build --release $EXTRA --target "$TARGET"

echo "pgo: stage 2/3 — training runs"
train() {
  env LLVM_PROFILE_FILE="$(winpath "$PROFILES")/memdex-%p-%m.profraw" "$@"
}
# Index-build heavy: every run builds a fresh 4500-note index (and runs the
# example queries against it). Six runs also give the query and snippet paths
# decent weight; the build path is what PGO helps most.
for _ in 1 2 3 4 5 6; do
  train "./$BIN" bench bench/example/cases.tsv --dir "$CORPUS" --no-model --quiet > /dev/null
done
train "./$BIN" bench bench/example/cases.tsv --dir "$SMALL" --no-model --quiet > /dev/null
# History: cold transcript scan, incremental reinsert and a query, twice.
for _ in 1 2; do
  HOME="$THOME" USERPROFILE="$THOME" train "./$BIN" search --read-only --source history cache > /dev/null 2>&1
done
HOME="$THOME" USERPROFILE="$THOME" train "./$BIN" search --read-only --source all "cache build deploy" > /dev/null 2>&1

echo "pgo: merging $(ls "$PROFILES" | grep -c profraw) profile files"
"$LLVM_PROFDATA" merge -o "$WORK/merged.profdata" "$PROFILES"/*.profraw

echo "pgo: stage 3/3 — optimised build with the profile"
RUSTFLAGS="-Cprofile-use=$(winpath "$WORK/merged.profdata")" cargo build --release $EXTRA --target "$TARGET"

echo "pgo: built $BIN ($(stat -c%s "$BIN" 2>/dev/null || stat -f%z "$BIN") bytes)"
