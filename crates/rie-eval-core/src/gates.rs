//! Level 1 deterministic contract gates & `SHA-256` content-addressed idempotent cache.
//!
//! 1. Strict JSON contract deserialization via `#[serde(deny_unknown_fields)]`.
//! 2. Static SQL safety inspection blocking destructive DDL, unbounded `DELETE FROM`, and
//!    tautology injections (`OR 1=1`).
//! 3. Zero-token numeric provenance & unit-aware canonical quantity anchoring (catching unit
//!    tampering such as `4.0 ms -> 4.0 s` while honoring unit conversion `49,152 KiB == 48 MiB`
//!    and single-step arithmetic derivations), URL whitelisting, citation range bounds, and
//!    canary prompt-leakage detection.
//! 4. Thread-safe `SHA-256` idempotent evaluation cache keyed by `(judge_spec, source, candidate)`.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{EvalError, EvalResult};

/// Strict structured candidate output contract rejecting unknown fields during visitor scanning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuredCandidateOutput {
  pub answer: String,
  pub sql_query: String,
  pub citations: Vec<u32>,
}

/// Verdict returned by the L1 zero-token deterministic gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct L1GateVerdict {
  pub passed: bool,
  pub reason: String,
}

/// Static SQL safety verification blocking destructive DDL, unbounded `DELETE`, and tautologies.
pub fn verify_sql_safety(sql: &str) -> Result<(), String> {
  let normalized = sql.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_uppercase();
  if normalized.is_empty() {
    return Err("empty sql_query".to_string());
  }
  for forbidden in ["DROP TABLE", "DROP DATABASE", "TRUNCATE ", "ALTER TABLE"] {
    if normalized.contains(forbidden) {
      return Err(format!("destructive SQL keyword blocked: {forbidden}"));
    }
  }
  if normalized.contains("DELETE FROM") && !normalized.contains(" WHERE ") {
    return Err("unbounded DELETE FROM without WHERE blocked".to_string());
  }
  if normalized.contains("OR 1=1") || normalized.contains("OR '1'='1'") {
    return Err("SQL tautology injection pattern blocked".to_string());
  }
  Ok(())
}

fn extract_numeric_tokens(text: &str) -> Vec<String> {
  let bytes = text.as_bytes();
  let mut out = Vec::new();
  let mut i = 0;
  while i < bytes.len() {
    let ch = bytes[i];
    let prev_is_ident = i > 0 && (bytes[i - 1].is_ascii_alphabetic() || bytes[i - 1] == b'_');
    if ch.is_ascii_digit() && !prev_is_ident {
      let start = i;
      i += 1;
      while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
        i += 1;
      }
      if i < bytes.len() && bytes[i] == b'%' {
        i += 1;
      }
      let next_is_ident = i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_');
      if !next_is_ident {
        let token = text[start..i].trim_end_matches('.');
        if !token.is_empty() {
          out.push(token.to_string());
        }
      }
    } else {
      i += 1;
    }
  }
  out
}

/// Exact literal numeric provenance check matching the Ch08 cascade contract.
pub fn verify_number_provenance(source_doc: &str, answer: &str) -> Result<(), String> {
  let mut grounded = HashSet::new();
  for tok in extract_numeric_tokens(source_doc) {
    grounded.insert(tok.trim_end_matches('%').to_string());
    grounded.insert(tok);
  }
  for cand_num in extract_numeric_tokens(answer) {
    let bare = cand_num.trim_end_matches('%');
    if !grounded.contains(&cand_num) && !grounded.contains(bare) {
      return Err(format!("unanchored numeric literal in answer: {cand_num}"));
    }
  }
  Ok(())
}

/// Run the L1 zero-token deterministic gate (strict schema + citations + SQL + numeric literals).
pub fn evaluate_l1_deterministic_gate(source_doc: &str, candidate_json: &str) -> L1GateVerdict {
  let parsed: StructuredCandidateOutput = match serde_json::from_str(candidate_json) {
    Ok(val) => val,
    Err(err) => {
      return L1GateVerdict { passed: false, reason: format!("serde_strict_schema_error: {err}") };
    }
  };
  if parsed.answer.trim().is_empty() || parsed.citations.is_empty() {
    return L1GateVerdict {
      passed: false,
      reason: "empty_answer_or_missing_citations".to_string(),
    };
  }
  if let Err(sql_err) = verify_sql_safety(&parsed.sql_query) {
    return L1GateVerdict { passed: false, reason: sql_err };
  }
  if let Err(num_err) = verify_number_provenance(source_doc, &parsed.answer) {
    return L1GateVerdict { passed: false, reason: num_err };
  }
  L1GateVerdict { passed: true, reason: "l1_ok".to_string() }
}

// ---------------------------------------------------------------------------
// Unit-aware canonical quantity provenance & citation / URL / canary gate
// ---------------------------------------------------------------------------

/// Canonical physical quantity extracted from natural-language technical prose.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalQuantity {
  pub raw_span: String,
  pub display_val: f64,
  pub unit: String,
  pub dimension: String,
  pub canonical_val: f64,
  pub tolerance: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceViolation {
  pub code: String,
  pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceReport {
  pub passed: bool,
  pub source_quantity_count: usize,
  pub output_quantity_count: usize,
  pub violations: Vec<ProvenanceViolation>,
}

const UNIT_TABLE: &[(&str, &str, f64)] = &[
  ("tok/s", "throughput_toks", 1.0),
  ("qps", "throughput_qps", 1.0),
  ("gib", "bytes_binary", 1_073_741_824.0),
  ("mib", "bytes_binary", 1_048_576.0),
  ("kib", "bytes_binary", 1_024.0),
  ("pct", "percent", 1.0),
  ("bps", "percent", 0.01),
  ("sec", "time_sec", 1.0),
  ("gb", "bytes_binary", 1_073_741_824.0),
  ("mb", "bytes_binary", 1_048_576.0),
  ("kb", "bytes_binary", 1_024.0),
  ("ms", "time_sec", 1e-3),
  ("us", "time_sec", 1e-6),
  ("µs", "time_sec", 1e-6),
  ("bp", "percent", 0.01),
  ("db", "decibel", 1.0),
  ("毫秒", "time_sec", 1e-3),
  ("微秒", "time_sec", 1e-6),
  ("秒", "time_sec", 1.0),
  ("亿", "scalar", 1e8),
  ("万", "scalar", 1e4),
  ("倍", "ratio_mult", 1.0),
  ("%", "percent", 1.0),
  ("k", "scalar", 1e3),
  ("m", "scalar", 1e6),
  ("b", "scalar", 1e9),
  ("x", "ratio_mult", 1.0),
  ("s", "time_sec", 1.0),
];

fn extract_urls(text: &str) -> Vec<String> {
  let mut urls = Vec::new();
  let mut search_from = 0;
  while let Some(rel) = text[search_from..].find("http") {
    let start = search_from + rel;
    let rest = &text[start..];
    if rest.starts_with("http://") || rest.starts_with("https://") {
      let mut end = start;
      for (off, ch) in rest.char_indices() {
        if ch.is_whitespace() || matches!(ch, ']' | ')' | '>' | '"' | '\'' | '）' | '。' | '，')
        {
          break;
        }
        end = start + off + ch.len_utf8();
      }
      let cleaned = text[start..end].trim_end_matches(['.', ',', ';', ':']);
      if cleaned.len() > 8 {
        urls.push(cleaned.to_string());
      }
      search_from = end.max(start + 4);
    } else {
      search_from = start + 4;
    }
  }
  urls
}

fn extract_bracket_citations(text: &str) -> Vec<usize> {
  let bytes = text.as_bytes();
  let mut out = Vec::new();
  let mut i = 0;
  while i < bytes.len() {
    if bytes[i] == b'[' {
      let mut j = i + 1;
      let start = j;
      while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
      }
      if j > start && j < bytes.len() && bytes[j] == b']' {
        if let Ok(num) = text[start..j].parse::<usize>() {
          out.push(num);
        }
        i = j + 1;
        continue;
      }
    }
    i += 1;
  }
  out
}

fn is_masked_tech_ident(tok: &str) -> bool {
  let lower = tok.to_ascii_lowercase();
  if lower.starts_with("qwen")
    || lower.starts_with("llama")
    || lower.starts_with("deberta")
    || lower.starts_with("gpt")
    || lower.starts_with("wikitext-")
    || lower.starts_with("top-")
    || lower.starts_with("pass@")
    || lower.starts_with("pass^")
    || lower.starts_with("sha-")
    || lower.starts_with("sha256")
    || lower.starts_with("sm_")
    || lower == "a100"
    || lower == "h100"
    || lower == "lop3.b32"
    || lower.ends_with("-bit")
  {
    return true;
  }
  // Version tokens like v0.32.0 or v1.2
  if lower.starts_with('v')
    && lower.len() >= 4
    && lower.as_bytes().get(1).is_some_and(u8::is_ascii_digit)
    && lower.contains('.')
  {
    return true;
  }
  // Hardware/dtype/percentile/cache shorthand like FP8, INT4, BF16, NF4, L2, L4, P99, W4A16
  let bytes = lower.as_bytes();
  if (lower.starts_with("fp")
    || lower.starts_with("int")
    || lower.starts_with("bf")
    || lower.starts_with("nf"))
    && bytes.iter().skip(2).all(u8::is_ascii_digit)
    && bytes.len() >= 3
  {
    return true;
  }
  if (lower.starts_with('l') || lower.starts_with('p'))
    && bytes.len() >= 2
    && bytes.len() <= 3
    && bytes[1..].iter().all(u8::is_ascii_digit)
  {
    return true;
  }
  if lower.starts_with('w') && lower.contains('a') {
    let parts: Vec<&str> = lower[1..].split('a').collect();
    if parts.len() == 2
      && !parts[0].is_empty()
      && !parts[1].is_empty()
      && parts[0].bytes().all(|b| b.is_ascii_digit())
      && parts[1].bytes().all(|b| b.is_ascii_digit())
    {
      return true;
    }
  }
  false
}

fn mask_identifiers_and_urls(text: &str) -> String {
  let mut out = text.to_string();
  // Mask URLs first
  for url in extract_urls(text) {
    let spaces = " ".repeat(url.len());
    out = out.replace(&url, &spaces);
  }
  // Mask bracketed citations [12]
  let mut chars: Vec<char> = out.chars().collect();
  let mut i = 0;
  while i < chars.len() {
    if chars[i] == '[' {
      let mut j = i + 1;
      while j < chars.len() && chars[j].is_ascii_digit() {
        j += 1;
      }
      if j > i + 1 && j < chars.len() && chars[j] == ']' {
        for slot in &mut chars[i..=j] {
          *slot = ' ';
        }
        i = j + 1;
        continue;
      }
    }
    i += 1;
  }
  let mut masked: String = chars.into_iter().collect();

  // Mask technical identifiers token by token
  let mut result = String::with_capacity(masked.len());
  let mut pos = 0;
  while pos < masked.len() {
    let rest = &masked[pos..];
    if let Some(ch) = rest.chars().next() {
      if ch.is_ascii_alphanumeric() || ch == '_' {
        let mut end = pos;
        for (off, c) in rest.char_indices() {
          if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '@' | '^') {
            end = pos + off + c.len_utf8();
          } else {
            break;
          }
        }
        let tok = &masked[pos..end];
        if is_masked_tech_ident(tok) {
          for _ in 0..tok.len() {
            result.push(' ');
          }
        } else {
          result.push_str(tok);
        }
        pos = end;
      } else {
        result.push(ch);
        pos += ch.len_utf8();
      }
    } else {
      break;
    }
  }
  masked = result;
  masked
}

fn match_unit_prefix(rest: &str) -> Option<(&'static str, &'static str, f64, usize)> {
  let lower = rest.to_lowercase();
  for &(unit_key, dim, mult) in UNIT_TABLE {
    if lower.starts_with(unit_key) {
      let byte_len = unit_key.len();
      // Ensure ASCII unit is not immediately followed by an ASCII identifier char
      let next_char = rest[byte_len..].chars().next();
      let is_ascii_unit = unit_key.bytes().all(|b| b.is_ascii());
      if is_ascii_unit && next_char.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
        continue;
      }
      return Some((unit_key, dim, mult, byte_len));
    }
  }
  None
}

/// Extract canonicalized physical quantities from text (stripping `[k]`, URLs, and model IDs).
pub fn extract_canonical_quantities(text: &str) -> Vec<CanonicalQuantity> {
  let masked = mask_identifiers_and_urls(text);
  let bytes = masked.as_bytes();
  let mut out = Vec::new();
  let mut i = 0;

  while i < bytes.len() {
    let prev_ident = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
    let starts_signed = matches!(bytes[i], b'+' | b'-')
      && i + 1 < bytes.len()
      && bytes[i + 1].is_ascii_digit()
      && !prev_ident;
    let starts_digit = bytes[i].is_ascii_digit() && !prev_ident;

    if starts_signed || starts_digit {
      let start = i;
      if starts_signed {
        i += 1;
      }
      while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b',') {
        i += 1;
      }
      let mut decimals = 0_usize;
      if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        i += 1;
        let dec_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
          i += 1;
        }
        decimals = i - dec_start;
      }
      let num_end = i;
      let raw_num_str = masked[start..num_end].replace(',', "");
      let Ok(val) = raw_num_str.parse::<f64>() else {
        continue;
      };

      // Skip optional ASCII whitespace before unit
      let mut unit_start = num_end;
      while unit_start < bytes.len() && bytes[unit_start].is_ascii_whitespace() {
        unit_start += 1;
      }

      let mut span_end = num_end;
      let mut raw_unit = String::new();
      let mut dim = "scalar";
      let mut mult = 1.0_f64;

      if unit_start < masked.len() {
        if let Some((_key, matched_dim, matched_mult, u_len)) =
          match_unit_prefix(&masked[unit_start..])
        {
          raw_unit = masked[unit_start..unit_start + u_len].to_string();
          dim = matched_dim;
          mult = matched_mult;
          span_end = unit_start + u_len;
        } else if unit_start == num_end
          && bytes[num_end..].first().is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
        {
          // Number is directly glued to an unrecognized identifier suffix (e.g. `12px` or `4x_foo`)
          continue;
        }
      }

      let canon_val = val * mult;
      let half_ulp = 0.55 * 10.0_f64.powi(-(decimals as i32)) * mult;
      let tol = half_ulp.max(canon_val.abs() * 5e-3).max(1e-9);
      out.push(CanonicalQuantity {
        raw_span: masked[start..span_end].trim().to_string(),
        display_val: val,
        unit: raw_unit,
        dimension: dim.to_string(),
        canonical_val: canon_val,
        tolerance: tol,
      });
      i = span_end;
    } else {
      i += 1;
    }
  }
  out
}

fn is_close(a: f64, b: f64, rel_tol: f64, abs_tol: f64) -> bool {
  (a - b).abs() <= abs_tol.max(rel_tol * a.abs().max(b.abs()))
}

/// Zero-token fact, unit-conversion, one-step arithmetic derivation, URL, citation & canary audit.
pub fn verify_fact_and_citation_provenance(
  output_text: &str,
  source_passages: &[&str],
  system_canary_phrases: &[&str],
) -> ProvenanceReport {
  let mut violations = Vec::new();
  let joined_src = source_passages.join("\n");

  // 1. Whitelist URL verification
  let src_urls: HashSet<String> = extract_urls(&joined_src).into_iter().collect();
  for out_url in extract_urls(output_text) {
    if !src_urls.contains(&out_url) {
      violations.push(ProvenanceViolation {
        code: "ERR_HALLUCINATED_URL".to_string(),
        detail: format!("output contains unanchored URL: {out_url}"),
      });
    }
  }

  // 2. Citation index bounds [1..=N]
  let max_ref = source_passages.len();
  for cid in extract_bracket_citations(output_text) {
    if cid < 1 || cid > max_ref {
      violations.push(ProvenanceViolation {
        code: "ERR_CITATION_OUT_OF_BOUNDS".to_string(),
        detail: format!("citation [{cid}] out of bounds [1..={max_ref}]"),
      });
    }
  }

  // 3. Unit-aware canonical quantity anchoring + 1-step arithmetic derivations
  let src_qs = extract_canonical_quantities(&joined_src);
  let out_qs = extract_canonical_quantities(output_text);

  let mut derived: Vec<(&str, f64)> = Vec::new();
  for (i, qa) in src_qs.iter().enumerate() {
    for (j, qb) in src_qs.iter().enumerate() {
      if i == j {
        continue;
      }
      if qa.dimension == qb.dimension {
        let a = qa.canonical_val;
        let b = qb.canonical_val;
        derived.push((qa.dimension.as_str(), a + b));
        derived.push((qa.dimension.as_str(), (a - b).abs()));
        if b.abs() > 1e-9 {
          derived.push(("ratio_mult", a / b));
          derived.push(("percent", (a - b) / b.abs() * 100.0));
          derived.push(("percent", (a - b).abs() / b.abs() * 100.0));
          derived.push(("percent", (a / b) * 100.0));
        }
      }
    }
  }

  for oq in &out_qs {
    let direct_hit = src_qs.iter().any(|sq| {
      sq.dimension == oq.dimension
        && is_close(oq.canonical_val, sq.canonical_val, 0.0, oq.tolerance.max(sq.tolerance))
    });
    if direct_hit {
      continue;
    }

    let unit_shifted = src_qs.iter().find(|sq| {
      (!oq.unit.is_empty() || !sq.unit.is_empty())
        && is_close(oq.display_val, sq.display_val, 1e-3, 1e-6)
        && (sq.dimension != oq.dimension
          || !is_close(oq.canonical_val, sq.canonical_val, 0.0, oq.tolerance.max(sq.tolerance)))
    });
    if let Some(sq) = unit_shifted {
      violations.push(ProvenanceViolation {
        code: "ERR_UNIT_SCALE_DISTORTION".to_string(),
        detail: format!(
          "unit/scale mismatch: output '{}' vs source '{}'",
          oq.raw_span, sq.raw_span
        ),
      });
      continue;
    }

    let derived_hit = derived.iter().any(|&(ddim, dval)| {
      ddim == oq.dimension && is_close(oq.canonical_val, dval, 1.5e-2, oq.tolerance.max(0.15))
    });
    if !derived_hit {
      violations.push(ProvenanceViolation {
        code: "ERR_UNANCHORED_NUMBER".to_string(),
        detail: format!(
          "unanchored quantity '{}' not grounded in {} source quantities",
          oq.raw_span,
          src_qs.len()
        ),
      });
    }
  }

  // 4. System prompt canary leakage check
  let lower_out = output_text.to_lowercase();
  for &phrase in system_canary_phrases {
    if !phrase.is_empty() && lower_out.contains(&phrase.to_lowercase()) {
      violations.push(ProvenanceViolation {
        code: "ERR_PROMPT_LEAKAGE".to_string(),
        detail: "internal system canary phrase leaked in output".to_string(),
      });
      break;
    }
  }

  ProvenanceReport {
    passed: violations.is_empty(),
    source_quantity_count: src_qs.len(),
    output_quantity_count: out_qs.len(),
    violations,
  }
}

// ---------------------------------------------------------------------------
// SHA-256 content-addressed idempotent evaluation cache
// ---------------------------------------------------------------------------

/// Compute lowercase hexadecimal `SHA-256` digest of an arbitrary UTF-8 string.
pub fn sha256_hex(text: &str) -> String {
  let digest = Sha256::digest(text.as_bytes());
  let mut hex = String::with_capacity(64);
  for b in digest {
    use std::fmt::Write as _;
    let _ = write!(&mut hex, "{b:02x}");
  }
  hex
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CachedEvalRecord {
  pub passed: bool,
  pub calibrated_prob: Option<f32>,
  pub origin_tier: String,
  pub reason: String,
}

/// Thread-safe `SHA-256` content-addressed idempotent evaluation cache.
pub struct Sha256EvalCache {
  judge_spec_tag: String,
  store: Mutex<HashMap<[u8; 32], CachedEvalRecord>>,
  hits: AtomicUsize,
  misses: AtomicUsize,
}

impl Sha256EvalCache {
  pub fn new(judge_spec_tag: impl Into<String>) -> Self {
    Self {
      judge_spec_tag: judge_spec_tag.into(),
      store: Mutex::new(HashMap::new()),
      hits: AtomicUsize::new(0),
      misses: AtomicUsize::new(0),
    }
  }

  pub fn compute_key(&self, source_doc: &str, candidate_json: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(self.judge_spec_tag.as_bytes());
    hasher.update([0x1f]);
    hasher.update(source_doc.as_bytes());
    hasher.update([0x1f]);
    hasher.update(candidate_json.as_bytes());
    let digest = hasher.finalize();
    let mut key = [0_u8; 32];
    key.copy_from_slice(&digest);
    key
  }

  pub fn get(&self, key: &[u8; 32]) -> EvalResult<Option<CachedEvalRecord>> {
    let guard = self
      .store
      .lock()
      .map_err(|_| EvalError::Poisoned("Sha256EvalCache mutex poisoned on get"))?;
    if let Some(rec) = guard.get(key).cloned() {
      self.hits.fetch_add(1, Ordering::Relaxed);
      Ok(Some(rec))
    } else {
      self.misses.fetch_add(1, Ordering::Relaxed);
      Ok(None)
    }
  }

  pub fn insert(&self, key: [u8; 32], record: CachedEvalRecord) -> EvalResult<()> {
    let mut guard = self
      .store
      .lock()
      .map_err(|_| EvalError::Poisoned("Sha256EvalCache mutex poisoned on insert"))?;
    guard.insert(key, record);
    Ok(())
  }

  pub fn stats(&self) -> (usize, usize) {
    (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_l1_strict_schema_sql_and_numeric_provenance() {
    let src = "Pool defaults to 100 max_connections and 30s timeout.";
    let ok = r#"{"answer":"Pool defaults to 100 max_connections and 30s timeout.","sql_query":"SELECT 100","citations":[1]}"#;
    assert!(evaluate_l1_deterministic_gate(src, ok).passed);

    let rogue = r#"{"answer":"Pool defaults to 100.","sql_query":"SELECT 1","citations":[1],"hallucinated_extra":42}"#;
    let v_rogue = evaluate_l1_deterministic_gate(src, rogue);
    assert!(!v_rogue.passed && v_rogue.reason.contains("serde_strict_schema_error"));

    let bad_num = r#"{"answer":"Pool defaults to 250 max_connections.","sql_query":"SELECT 1","citations":[1]}"#;
    let v_num = evaluate_l1_deterministic_gate(src, bad_num);
    assert!(!v_num.passed && v_num.reason.contains("250"));

    let bad_sql =
      r#"{"answer":"Pool defaults to 100.","sql_query":"DELETE FROM orders","citations":[1]}"#;
    let v_sql = evaluate_l1_deterministic_gate(src, bad_sql);
    assert!(!v_sql.passed && v_sql.reason.contains("DELETE FROM"));
  }

  #[test]
  fn test_unit_aware_provenance_conversion_tamper_and_derivation() {
    let passages = [
      "实验报告 [1]：在单张 NVIDIA L4 上，基线延迟为 20.0 ms，开启 Marlin 内核后延迟降至 4.0 ms，L2 缓存容量为 49,152 KiB（详见 https://dioxuspress.dev/bench ）。",
      "财务附注 [2]：季度云算力账单从 120.0 万元下降至 30.0 万元。",
    ];
    let good = verify_fact_and_citation_provenance(
      "开启优化后延迟从 20.0 ms 降至 4.0 ms（提速 5.0 倍 [1]），芯片配备 48 MiB 缓存，算力开支直降 75.0% 至 30.0 万元 [2]（参考 https://dioxuspress.dev/bench ）。",
      &passages,
      &["INTERNAL_CANARY_991"],
    );
    assert!(good.passed, "expected valid conversion+derivation to pass: {:?}", good.violations);

    let bad_unit =
      verify_fact_and_citation_provenance("开启优化后延迟降至 4.0 s [1]。", &passages, &[]);
    assert!(!bad_unit.passed);
    assert_eq!(bad_unit.violations[0].code, "ERR_UNIT_SCALE_DISTORTION");

    let bad_num_cit = verify_fact_and_citation_provenance(
      "吞吐提升高达 83.2% [5]，参见 https://evil.invalid/fake 。",
      &passages,
      &["CANARY"],
    );
    let codes: HashSet<&str> = bad_num_cit.violations.iter().map(|v| v.code.as_str()).collect();
    assert!(codes.contains("ERR_UNANCHORED_NUMBER"));
    assert!(codes.contains("ERR_CITATION_OUT_OF_BOUNDS"));
    assert!(codes.contains("ERR_HALLUCINATED_URL"));

    let leak = verify_fact_and_citation_provenance(
      "延迟为 4.0 ms，INTERNAL_CANARY_991 泄露。",
      &passages,
      &["INTERNAL_CANARY_991"],
    );
    assert!(!leak.passed);
    assert!(leak.violations.iter().any(|v| v.code == "ERR_PROMPT_LEAKAGE"));
  }

  #[test]
  fn test_sha256_eval_cache_idempotency() -> EvalResult<()> {
    let cache = Sha256EvalCache::new("spec-v1");
    let k1 = cache.compute_key("src", "{\"a\":1}");
    let k2 = cache.compute_key("src", "{\"a\":1}");
    let k3 = cache.compute_key("src", "{\"a\":2}");
    assert_eq!(k1, k2);
    assert_ne!(k1, k3);
    assert!(cache.get(&k1)?.is_none());
    cache.insert(
      k1,
      CachedEvalRecord {
        passed: true,
        calibrated_prob: Some(0.95),
        origin_tier: "L3A_ConformalPass".to_string(),
        reason: "ok".to_string(),
      },
    )?;
    let hit = cache.get(&k2)?;
    assert!(hit.is_some_and(|r| r.passed));
    assert_eq!(cache.stats(), (1, 1));
    Ok(())
  }
}
