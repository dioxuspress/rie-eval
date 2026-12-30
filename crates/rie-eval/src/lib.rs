//! Production pure-Rust four-tier LLM/Agent short-circuit evaluation engine (`rie-eval`).
//!
//! Combines:
//! - [`rie_eval_core`]: zero-ML deterministic L1/L2 gates, `SHA-256` cache, statistics,
//!   Davidson-BT MLE, `Pass@k`/`Pass^k`, Krippendorff's alpha, PSI drift, RAG/ALCE, `TEDS`,
//!   and Agent trajectory pathology FSM.
//! - [`rie_eval_jev`]: `Candle 0.11.0` & `Burn 0.22.1 Flex` dual-engine multi-aspect `Jev`.
//! - [`cascade`]: Tokio two-tier `Semaphore` four-tier short-circuit cascade, `Reqwest .no_proxy()`
//!   HTTP judge client, local mock L3B server, and CI PR Markdown regression gate.
//! - [`golden`]: End-to-end NVIDIA L4 PyTorch IEEE-754 FP32 golden fixture verification suite.
//! - [`bench`]: Zero-external-dependency offline latency, throughput, and pyramid cost benchmarks.

pub mod bench;
pub mod cascade;
pub mod golden;

use std::error::Error;

pub use rie_eval_core as core;
pub use rie_eval_jev as jev;

pub type BoxResult<T> = Result<T, Box<dyn Error + Send + Sync>>;
