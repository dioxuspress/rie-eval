//! Level 2 deterministic lexical metrics, Tantivy-compatible Okapi BM25, and
//! compositional clause-polarity + technical entity set-diff screening.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LexicalMatchMetrics {
  pub exact_match: f64,
  pub precision: f64,
  pub recall: f64,
  pub token_f1: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlippedClause {
  pub ref_clause: String,
  pub cand_clause: String,
  pub ref_polarity: i8,
  pub cand_polarity: i8,
  pub token_overlap: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityPolarityDiffReport {
  pub passed: bool,
  pub entity_recall: f64,
  pub ref_entities: Vec<String>,
  pub cand_entities: Vec<String>,
  pub missing_entities: Vec<String>,
  pub unanchored_extra_entities: Vec<String>,
  pub polarity_flip_detected: bool,
  pub flipped_clauses: Vec<FlippedClause>,
}

fn is_cjk(ch: char) -> bool {
  ('\u{4E00}'..='\u{9FFF}').contains(&ch)
}

fn is_ascii_word(ch: char) -> bool {
  ch.is_ascii_alphanumeric() || ch == '_'
}

/// Mixed CJK / technical-identifier tokenizer preserving compound tokens (`v0.32.0`, `foo::bar`, `--flag`).
pub fn tokenize_mixed(text: &str) -> Vec<String> {
  let cleaned = text.trim().to_lowercase();
  let chars: Vec<char> = cleaned.chars().collect();
  let mut out = Vec::new();
  let mut i = 0;

  while i < chars.len() {
    let ch = chars[i];
    if ch.is_whitespace() {
      i += 1;
      continue;
    }
    if is_ascii_word(ch) {
      let start = i;
      i += 1;
      while i < chars.len() {
        if is_ascii_word(chars[i]) {
          i += 1;
        } else if matches!(chars[i], '-' | '.' | ':' | '/')
          && i + 1 < chars.len()
          && is_ascii_word(chars[i + 1])
        {
          i += 2;
        } else {
          break;
        }
      }
      out.push(chars[start..i].iter().collect());
    } else if is_cjk(ch) {
      out.push(ch.to_string());
      i += 1;
    } else {
      if !matches!(ch, '`' | '"' | '\'') {
        out.push(ch.to_string());
      }
      i += 1;
    }
  }
  out
}

/// Exact Match + multiset Token Precision / Recall / F1.
pub fn exact_match_and_token_f1(prediction: &str, reference: &str) -> LexicalMatchMetrics {
  let pred_toks = tokenize_mixed(prediction);
  let ref_toks = tokenize_mixed(reference);
  let em = if pred_toks == ref_toks { 1.0 } else { 0.0 };

  if pred_toks.is_empty() && ref_toks.is_empty() {
    return LexicalMatchMetrics { exact_match: 1.0, precision: 1.0, recall: 1.0, token_f1: 1.0 };
  }
  if pred_toks.is_empty() || ref_toks.is_empty() {
    return LexicalMatchMetrics { exact_match: em, precision: 0.0, recall: 0.0, token_f1: 0.0 };
  }

  let mut ref_counts: HashMap<&str, usize> = HashMap::new();
  for tok in &ref_toks {
    *ref_counts.entry(tok.as_str()).or_insert(0) += 1;
  }
  let mut overlap = 0_usize;
  for tok in &pred_toks {
    if let Some(cnt) = ref_counts.get_mut(tok.as_str())
      && *cnt > 0
    {
      *cnt -= 1;
      overlap += 1;
    }
  }
  let precision = (overlap as f64) / (pred_toks.len() as f64);
  let recall = (overlap as f64) / (ref_toks.len() as f64);
  let token_f1 =
    if precision + recall == 0.0 { 0.0 } else { 2.0 * precision * recall / (precision + recall) };
  LexicalMatchMetrics { exact_match: em, precision, recall, token_f1 }
}

/// Rolling-DP Longest Common Subsequence `ROUGE-L` F-score (`O(min(m, n))` auxiliary memory).
pub fn rouge_l_f1(prediction: &str, reference: &str, beta: f64) -> f64 {
  let px = tokenize_mixed(prediction);
  let ry = tokenize_mixed(reference);
  if px.is_empty() && ry.is_empty() {
    return 1.0;
  }
  if px.is_empty() || ry.is_empty() {
    return 0.0;
  }

  let mut prev = vec![0_usize; ry.len() + 1];
  let mut curr = vec![0_usize; ry.len() + 1];
  for tok_x in &px {
    curr[0] = 0;
    for (j, tok_y) in ry.iter().enumerate() {
      curr[j + 1] = if tok_x == tok_y { prev[j] + 1 } else { curr[j].max(prev[j + 1]) };
    }
    std::mem::swap(&mut prev, &mut curr);
  }

  let lcs = prev[ry.len()];
  let prec = (lcs as f64) / (px.len() as f64);
  let rec = (lcs as f64) / (ry.len() as f64);
  if prec + rec == 0.0 {
    return 0.0;
  }
  let b2 = beta * beta;
  ((1.0 + b2) * prec * rec) / (rec + b2 * prec)
}

/// Okapi BM25 matching `tantivy 0.27` `Bm25Weight` (`k1 = 1.2`, `b = 0.75`).
pub fn bm25_tantivy_scores(query: &str, docs: &[&str], k1: f64, b: f64) -> Vec<f64> {
  if docs.is_empty() {
    return Vec::new();
  }
  let q_terms = tokenize_mixed(query);
  let doc_toks: Vec<Vec<String>> = docs.iter().map(|d| tokenize_mixed(d)).collect();
  let n_docs = doc_toks.len() as f64;
  let total_len: usize = doc_toks.iter().map(Vec::len).sum();
  let avgdl = ((total_len as f64) / n_docs).max(1e-9);
  let mut scores = vec![0.0_f64; doc_toks.len()];

  for term in &q_terms {
    let df = doc_toks.iter().filter(|toks| toks.iter().any(|t| t == term)).count() as f64;
    let idf = (1.0 + (n_docs - df + 0.5) / (df + 0.5)).ln();
    for (idx, toks) in doc_toks.iter().enumerate() {
      let tf = toks.iter().filter(|t| *t == term).count() as f64;
      if tf == 0.0 {
        continue;
      }
      let dl = toks.len() as f64;
      let denom = tf + k1 * (1.0 - b + b * (dl / avgdl));
      scores[idx] += idf * (tf * (k1 + 1.0)) / denom;
    }
  }
  scores
}

fn is_camel_case(tok: &str) -> bool {
  let mut transitions = 0_usize;
  let mut prev_upper = false;
  let mut has_lower = false;
  for (idx, ch) in tok.chars().enumerate() {
    if ch.is_ascii_uppercase() {
      if idx == 0 || !prev_upper {
        transitions += 1;
      }
      prev_upper = true;
    } else if ch.is_ascii_lowercase() {
      has_lower = true;
      prev_upper = false;
    } else {
      prev_upper = false;
    }
  }
  transitions >= 2 && has_lower
}

fn is_acronym(tok: &str) -> bool {
  let bytes = tok.as_bytes();
  bytes.len() >= 2 && bytes[0].is_ascii_uppercase() && bytes[1].is_ascii_uppercase()
}

fn add_norm_entity(found: &mut BTreeSet<String>, raw: &str) {
  let norm: String = raw
    .trim()
    .trim_matches('`')
    .chars()
    .filter(|c| !c.is_whitespace())
    .collect::<String>()
    .to_lowercase();
  if norm.is_empty() {
    return;
  }
  if (norm != "0" && norm != "1") || norm.contains('%') || norm.contains('s') || norm.contains('.')
  {
    found.insert(norm);
  }
}

/// Extract technical entities: backtick spans, CLI flags, Rust paths, snake_case, CamelCase/acronyms, and numeric+unit spans.
pub fn extract_entities(text: &str) -> BTreeSet<String> {
  let mut found = BTreeSet::new();

  // 1. Backtick-quoted spans
  let mut in_bt = false;
  let mut bt_start = 0_usize;
  for (idx, ch) in text.char_indices() {
    if ch == '`' {
      if in_bt {
        add_norm_entity(&mut found, &text[bt_start..idx]);
        in_bt = false;
      } else {
        bt_start = idx + 1;
        in_bt = true;
      }
    }
  }

  // 2. Scan identifier/flag/number tokens
  let bytes = text.as_bytes();
  let mut i = 0;
  while i < bytes.len() {
    // CLI flag `--foo-bar`
    if bytes[i] == b'-'
      && i + 2 < bytes.len()
      && bytes[i + 1] == b'-'
      && bytes[i + 2].is_ascii_alphanumeric()
    {
      let start = i;
      i += 2;
      while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'-' | b'_'))
      {
        i += 1;
      }
      add_norm_entity(&mut found, &text[start..i]);
      continue;
    }

    // Numeric + optional unit span
    let prev_ident = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
    if bytes[i].is_ascii_digit() && !prev_ident {
      let start = i;
      while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
      }
      if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
          i += 1;
        }
      }
      let num_end = i;
      let mut u_pos = num_end;
      while u_pos < bytes.len() && bytes[u_pos].is_ascii_whitespace() {
        u_pos += 1;
      }
      let rest_lower = text[u_pos..].to_lowercase();
      let unit_len = ["gib", "mib", "kib", "gb", "mb", "kb", "ms", "us", "ns", "s", "%", "x", "×"]
        .iter()
        .find_map(|u| {
          if rest_lower.starts_with(u) {
            let after = text[u_pos + u.len()..].chars().next();
            if u.is_ascii() && after.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
              None
            } else {
              Some(u.len())
            }
          } else {
            None
          }
        });
      if let Some(ulen) = unit_len {
        i = u_pos + ulen;
      }
      add_norm_entity(&mut found, &text[start..i]);
      continue;
    }

    // Identifier / Rust path / snake_case / CamelCase / Acronym
    if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
      let start = i;
      while i < bytes.len() {
        if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
          i += 1;
        } else if bytes[i] == b':' && i + 2 < bytes.len() && bytes[i + 1] == b':' {
          i += 2;
        } else if matches!(bytes[i], b'.' | b'-')
          && i + 1 < bytes.len()
          && bytes[i + 1].is_ascii_alphanumeric()
        {
          i += 1;
        } else {
          break;
        }
      }
      let tok = &text[start..i];
      if tok.contains("::")
        || (tok.contains('_')
          && tok.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'))
        || is_camel_case(tok)
        || is_acronym(tok)
      {
        add_norm_entity(&mut found, tok);
      }
      continue;
    }

    i += 1;
  }
  found
}

fn count_non_overlapping(haystack: &str, patterns: &[&str]) -> usize {
  let mut count = 0_usize;
  let mut i = 0;
  let bytes = haystack.as_bytes();
  while i < bytes.len() {
    let slice = &haystack[i..];
    if let Some(&pat) = patterns.iter().find(|&&p| {
      if !slice.starts_with(p) {
        return false;
      }
      // Special guard: 不可 not followed by 变/约/逆/分 (e.g. 不可变)
      if p == "不可"
        && let Some(next) = slice[p.len()..].chars().next()
        && matches!(next, '变' | '约' | '逆' | '分')
      {
        return false;
      }
      if p.is_ascii() {
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphabetic();
        let after_ok = slice[p.len()..].chars().next().is_none_or(|c| !c.is_ascii_alphabetic());
        prev_ok && after_ok
      } else {
        true
      }
    }) {
      count += 1;
      i += pat.len();
    } else if let Some(ch) = slice.chars().next() {
      i += ch.len_utf8();
    } else {
      break;
    }
  }
  count
}

/// Compositional clause polarity (`+1` affirmative, `-1` negative); double negation (`严禁关闭`) resolves to `+1`.
pub fn clause_polarity(clause: &str) -> i8 {
  let lower = clause.to_lowercase();
  const NEG_OPS: &[&str] = &[
    "严禁",
    "禁止",
    "切勿",
    "请勿",
    "不得",
    "绝不",
    "不可",
    "不建议",
    "不准",
    "并非",
    "不依赖",
    "不是",
    "不支持",
    "must not",
    "do not",
    "does not",
    "should not",
    "forbidden",
    "prohibited",
    "forbid",
    "prohibit",
    "rejects",
    "reject",
    "cannot",
    "don't",
    "can't",
    "never",
  ];
  const NEG_ACTIONS: &[&str] = &[
    "关闭",
    "禁用",
    "停用",
    "跳过",
    "忽略",
    "移除",
    "取消",
    "拒绝",
    "turn off",
    "disabling",
    "disabled",
    "disables",
    "disable",
    "skipping",
    "bypassing",
    "bypass",
    "drop",
    "skip",
    "omit",
  ];

  let neg_ops = count_non_overlapping(&lower, NEG_OPS);
  let neg_acts = count_non_overlapping(&lower, NEG_ACTIONS);
  let s1: i8 = if neg_ops % 2 == 1 { -1 } else { 1 };
  let s2: i8 = if neg_acts % 2 == 1 { -1 } else { 1 };
  s1 * s2
}

fn split_clauses(text: &str) -> Vec<&str> {
  text
    .split(['，', ',', '。', '；', ';', '！', '!', '？', '?', '\n'])
    .map(str::trim)
    .filter(|s| !s.is_empty())
    .collect()
}

/// Screen candidate against reference by technical entity recall (`>= 0.85`) and clause-level polarity flip detection.
pub fn entity_and_polarity_diff(reference: &str, candidate: &str) -> EntityPolarityDiffReport {
  let ref_ents = extract_entities(reference);
  let cand_ents = extract_entities(candidate);
  let missing: Vec<String> = ref_ents.difference(&cand_ents).cloned().collect();
  let extra: Vec<String> = cand_ents.difference(&ref_ents).cloned().collect();
  let entity_recall = if ref_ents.is_empty() {
    1.0
  } else {
    (ref_ents.intersection(&cand_ents).count() as f64) / (ref_ents.len() as f64)
  };

  let ref_clauses = split_clauses(reference);
  let cand_clauses = split_clauses(candidate);
  let mut flipped_clauses = Vec::new();

  for &rc in &ref_clauses {
    let rc_toks: HashSet<String> = tokenize_mixed(rc).into_iter().collect();
    let rc_pol = clause_polarity(rc);
    for &cc in &cand_clauses {
      let cc_toks: HashSet<String> = tokenize_mixed(cc).into_iter().collect();
      let denom = rc_toks.len().min(cc_toks.len()).max(1);
      let overlap_ratio = (rc_toks.intersection(&cc_toks).count() as f64) / (denom as f64);
      let cc_pol = clause_polarity(cc);
      if overlap_ratio >= 0.45 && rc_pol != cc_pol {
        flipped_clauses.push(FlippedClause {
          ref_clause: rc.to_string(),
          cand_clause: cc.to_string(),
          ref_polarity: rc_pol,
          cand_polarity: cc_pol,
          token_overlap: (overlap_ratio * 10_000.0).round() / 10_000.0,
        });
      }
    }
  }

  let passed = entity_recall >= 0.85 && flipped_clauses.is_empty();
  EntityPolarityDiffReport {
    passed,
    entity_recall,
    ref_entities: ref_ents.into_iter().collect(),
    cand_entities: cand_ents.into_iter().collect(),
    missing_entities: missing,
    unanchored_extra_entities: extra,
    polarity_flip_detected: !flipped_clauses.is_empty(),
    flipped_clauses,
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_em_token_f1_rouge_l_and_bm25_exactness() {
    let m = exact_match_and_token_f1(
      "高并发网关严禁开启自动重试，请求超时设为 30s。",
      "高并发网关严禁开启自动重试，请求超时设为 30s。",
    );
    assert!((m.exact_match - 1.0).abs() < 1e-12);
    assert!((m.token_f1 - 1.0).abs() < 1e-12);
    assert!((rouge_l_f1("a b c d", "a c d", 1.0) - (2.0 * 0.75 * 1.0 / 1.75)).abs() < 1e-12);

    let docs = [
      "tantivy bm25 scorer uses block max wand pruning on postings",
      "vllm blockpool lru cache manages kv blocks on gpu",
      "tantivy indexwriter commits immutable segments and bm25 fieldnorm",
    ];
    let scores = bm25_tantivy_scores("tantivy bm25", &docs, 1.2, 0.75);
    assert_eq!(scores.len(), 3);
    assert!(scores[0] > 0.5 && scores[1] == 0.0 && scores[2] > 0.5);
    assert!(scores[2] > scores[0] || (scores[0] - scores[2]).abs() < 0.05);
  }

  #[test]
  fn test_compositional_polarity_and_entity_diff() {
    // Flip: 严禁开启 vs 推荐开启 -> must block
    let c1 = entity_and_polarity_diff(
      "高并发网关严禁开启自动重试，请求超时设为 30s。",
      "高并发网关推荐开启自动重试，请求超时设为 30s。",
    );
    assert!(c1.polarity_flip_detected && !c1.passed);

    // Double negation equivalence: 严禁关闭 == 必须开启 -> must accept
    let c2 = entity_and_polarity_diff(
      "生产环境严禁关闭 TLS 双向认证，最低版本 TLSv1.3。",
      "生产环境必须开启 TLS 双向认证，最低版本 TLSv1.3。",
    );
    assert!(!c2.polarity_flip_detected && c2.passed);

    // Entity/number/unit tampering -> must block
    let c3 = entity_and_polarity_diff(
      "SGLang 需配置 `--mem-fraction-static` 为 0.85，显存上限 22.03GiB。",
      "SGLang 需配置 `--mem-fraction-static` 为 0.68，显存上限 22.03MiB。",
    );
    assert!(!c3.passed && c3.entity_recall < 0.85);
  }
}
