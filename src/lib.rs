//! memdex as a library: the in-memory note index, the transcript ("history") index and
//! the shared vault writer. The `memdex` binary (MCP server and CLI) is built on it, and
//! the Criterion benchmarks in `benches/` call it directly.

pub mod config;
pub mod doctor;
pub mod embed;
pub mod fts;
pub mod index;
pub mod porter;
pub mod remember;
pub mod transcripts;
