//! Zero-ML, zero-async pure-Rust evaluation kernels for `rie-eval`.
//!
//! Covers all deterministic algorithmic cores across the 4-tier LLM/Agent evaluation pyramid:
//! - [`gates`]: L1 strict schema (`deny_unknown_fields`), SQL safety, unit-aware numeric &
//!   citation provenance verification, and thread-safe `SHA-256` idempotent caching.
//! - [`lexical`]: Mixed CJK/technical tokenizer, Exact Match, multiset Token-F1, rolling-DP
//!   ROUGE-L, Tantivy-compatible Okapi BM25, and multiplicative clause-polarity + entity set-diff.
//! - [`stats`]: Rogan-Gladen debiasing, `PPI++`, Wilson CI, exact paired McNemar, MDE power,
//!   stratified paired Bootstrap, MAP Platt scaling, ECE/Brier/AURC, Mondrian Split Conformal
//!   dual thresholds, Davidson-Bradley-Terry MLE, `Pass@k`/`Pass^k` MVUE, Cohen's kappa/PABAK,
//!   missing-data Krippendorff's alpha, and `PSI / Jeffreys KL` drift probes.
//! - [`rag_teds`]: `nDCG@k`, MRR, Context Precision, Markdown AST chunk-integrity audit, ALCE
//!   leave-one-out citation verification, Zhang-Shasha HTML Table Tree Edit Distance (`TEDS`),
//!   and 2D bounding-box `IoU / GIoU`.
//! - [`agent`]: Deterministic O(T) Agent trajectory pathology FSM and path-independent Outcome
//!   State Diff with canonical SHA-256 Merkle fingerprinting.

pub mod agent;
pub mod gates;
pub mod lexical;
pub mod rag_teds;
pub mod stats;

use std::fmt;

/// Typed error returned across `rie-eval-core` without panicking (`unwrap`/`expect` denied).
#[derive(Debug)]
pub enum EvalError {
  InvalidInput(String),
  Solver(String),
  Poisoned(&'static str),
  Json(serde_json::Error),
  Io(std::io::Error),
}

impl fmt::Display for EvalError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
      Self::Solver(msg) => write!(f, "solver failure: {msg}"),
      Self::Poisoned(msg) => write!(f, "lock poisoned: {msg}"),
      Self::Json(err) => write!(f, "json error: {err}"),
      Self::Io(err) => write!(f, "io error: {err}"),
    }
  }
}

impl std::error::Error for EvalError {
  fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
    match self {
      Self::Json(err) => Some(err),
      Self::Io(err) => Some(err),
      Self::InvalidInput(_) | Self::Solver(_) | Self::Poisoned(_) => None,
    }
  }
}

impl From<serde_json::Error> for EvalError {
  fn from(err: serde_json::Error) -> Self {
    Self::Json(err)
  }
}

impl From<std::io::Error> for EvalError {
  fn from(err: std::io::Error) -> Self {
    Self::Io(err)
  }
}

pub type EvalResult<T> = Result<T, EvalError>;
