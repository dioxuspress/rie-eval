//! RAG Quartet retrieval & ALCE citation verification + Zhang-Shasha ordered HTML Table Tree
//! Edit Distance (`TEDS`) and 2D bounding-box `IoU / GIoU`.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Ch06 Part A: Retrieval Ranking, Markdown AST Chunker Audit, and ALCE Citations
// ---------------------------------------------------------------------------

/// Exponential-gain Normalized Discounted Cumulative Gain (`nDCG@k`).
pub fn ndcg_at_k(relevances: &[f64], ideal_relevances: &[f64], k: usize) -> f64 {
  let dcg = |rels: &[f64]| -> f64 {
    rels
      .iter()
      .take(k)
      .enumerate()
      .map(|(idx, &r)| (2.0_f64.powf(r) - 1.0) / ((idx + 2) as f64).log2())
      .sum()
  };
  let mut ideal_sorted = ideal_relevances.to_vec();
  ideal_sorted.sort_by(|a, b| b.total_cmp(a));
  let idcg = dcg(&ideal_sorted);
  if idcg <= 1e-12 { 0.0 } else { dcg(relevances) / idcg }
}

/// Mean Reciprocal Rank (`MRR`) for a single binary relevance hit sequence.
pub fn mrr_score(binary_hits: &[u8]) -> f64 {
  for (idx, &hit) in binary_hits.iter().enumerate() {
    if hit > 0 {
      return 1.0 / ((idx + 1) as f64);
    }
  }
  0.0
}

/// RAGAS rank-weighted `Context Precision@K`.
pub fn context_precision_at_k(binary_relevances: &[u8], k: Option<usize>) -> f64 {
  let limit = k.unwrap_or(binary_relevances.len()).min(binary_relevances.len());
  let sliced = &binary_relevances[..limit];
  let total_rel = sliced.iter().filter(|&&r| r > 0).count();
  if total_rel == 0 {
    return 0.0;
  }
  let mut weighted_sum = 0.0;
  let mut running_hits = 0_usize;
  for (idx, &r) in sliced.iter().enumerate() {
    if r > 0 {
      running_hits += 1;
      weighted_sum += (running_hits as f64) / ((idx + 1) as f64);
    }
  }
  weighted_sum / (total_rel as f64)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkIntegrityReport {
  pub n_chunks: usize,
  pub structural_damage_rate: f64,
  pub broken_code_fence_count: usize,
  pub broken_display_math_count: usize,
  pub orphan_table_fragment_count: usize,
  pub missing_breadcrumb_rate: f64,
}

fn is_markdown_table_sep(line: &str) -> bool {
  let trimmed = line.trim();
  if !trimmed.starts_with('|') {
    return false;
  }
  let after = trimmed[1..].trim_start();
  let after = after.strip_prefix(':').unwrap_or(after);
  after.starts_with("--")
}

/// Audit Markdown chunks for split code fences, broken `$$` math blocks, orphan tables, and missing headings.
pub fn chunk_integrity_audit(chunks: &[String]) -> ChunkIntegrityReport {
  let mut broken_code = 0_usize;
  let mut broken_math = 0_usize;
  let mut orphan_table = 0_usize;
  let mut missing_heading = 0_usize;
  let mut damaged = 0_usize;

  for ch in chunks {
    let fence_count = ch.lines().filter(|ln| ln.starts_with("```")).count();
    let has_broken_code = fence_count % 2 == 1;
    let has_broken_math = ch.matches("$$").count() % 2 == 1;
    let non_empty: Vec<&str> = ch.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let table_rows: Vec<&str> =
      non_empty.iter().copied().filter(|l| l.starts_with('|') && l.ends_with('|')).collect();
    let has_sep = table_rows.iter().any(|l| is_markdown_table_sep(l));
    let has_orphan_table = !table_rows.is_empty() && !has_sep;

    if has_broken_code {
      broken_code += 1;
    }
    if has_broken_math {
      broken_math += 1;
    }
    if has_orphan_table {
      orphan_table += 1;
    }
    if !non_empty.iter().any(|l| l.starts_with('#')) {
      missing_heading += 1;
    }
    if has_broken_code || has_broken_math || has_orphan_table {
      damaged += 1;
    }
  }

  let n = chunks.len().max(1) as f64;
  ChunkIntegrityReport {
    n_chunks: chunks.len(),
    structural_damage_rate: (damaged as f64) / n,
    broken_code_fence_count: broken_code,
    broken_display_math_count: broken_math,
    orphan_table_fragment_count: orphan_table,
    missing_breadcrumb_rate: (missing_heading as f64) / n,
  }
}

/// Naive fixed-character Markdown chunker (baseline exhibiting structural split damage).
pub fn naive_fixed_char_chunker(markdown: &str, max_chars: usize) -> Vec<String> {
  let step = max_chars.max(1);
  let chars: Vec<char> = markdown.chars().collect();
  chars
    .chunks(step)
    .map(|slice| slice.iter().collect::<String>())
    .filter(|s| !s.trim().is_empty())
    .collect()
}

/// Structure-aware Markdown chunker preserving atomic code fences, `$$` math blocks, tables, and H1/H2 breadcrumbs.
pub fn structure_aware_markdown_chunker(markdown: &str, target_chars: usize) -> Vec<String> {
  let lines: Vec<&str> = markdown.lines().collect();
  let mut blocks: Vec<(String, String)> = Vec::new();
  let mut h1 = String::new();
  let mut h2 = String::new();
  let mut idx = 0;

  while idx < lines.len() {
    let ln = lines[idx];
    let stripped = ln.trim();
    if stripped.starts_with("# ") {
      h1 = stripped.to_string();
      h2.clear();
      idx += 1;
      continue;
    }
    if stripped.starts_with("## ") {
      h2 = stripped.to_string();
      idx += 1;
      continue;
    }
    let crumb = match (h1.is_empty(), h2.is_empty()) {
      (true, true) => "# 文档正文".to_string(),
      (false, true) => h1.clone(),
      (true, false) => h2.clone(),
      (false, false) => format!("{h1} > {h2}"),
    };

    if stripped.starts_with("```") {
      let mut buf = vec![ln];
      idx += 1;
      while idx < lines.len() {
        buf.push(lines[idx]);
        if lines[idx].trim().starts_with("```") {
          idx += 1;
          break;
        }
        idx += 1;
      }
      blocks.push((crumb, buf.join("\n")));
    } else if stripped.starts_with("$$") {
      let mut buf = vec![ln];
      idx += 1;
      if stripped == "$$" {
        while idx < lines.len() {
          buf.push(lines[idx]);
          if lines[idx].trim() == "$$" {
            idx += 1;
            break;
          }
          idx += 1;
        }
      }
      blocks.push((crumb, buf.join("\n")));
    } else if stripped.starts_with('|') && stripped.ends_with('|') {
      let mut tbl = Vec::new();
      while idx < lines.len() && lines[idx].trim().starts_with('|') {
        tbl.push(lines[idx]);
        idx += 1;
      }
      blocks.push((crumb, tbl.join("\n")));
    } else if !stripped.is_empty() {
      blocks.push((crumb, ln.to_string()));
      idx += 1;
    } else {
      idx += 1;
    }
  }

  let mut chunks = Vec::new();
  let mut cur_crumb = String::new();
  let mut cur_body: Vec<String> = Vec::new();
  for (crumb, blk) in blocks {
    let cur_len: usize = cur_body.iter().map(|s| s.chars().count()).sum();
    let projected = cur_len + blk.chars().count();
    if !cur_body.is_empty() && (crumb != cur_crumb || projected > target_chars) {
      chunks.push(format!("{cur_crumb}\n{}", cur_body.join("\n")));
      cur_body = vec![blk];
      cur_crumb = crumb;
    } else {
      cur_crumb = crumb;
      cur_body.push(blk);
    }
  }
  if !cur_body.is_empty() {
    chunks.push(format!("{cur_crumb}\n{}", cur_body.join("\n")));
  }
  chunks
}

/// Split answer into `(clean_sentence, sorted_1based_doc_ids)` without breaking decimals or Rust paths.
pub fn parse_sentence_citations(answer: &str) -> Vec<(String, Vec<usize>)> {
  let chars: Vec<char> = answer.chars().collect();
  let mut raw_sents = Vec::new();
  let mut start = 0_usize;
  let mut i = 0_usize;
  while i < chars.len() {
    let ch = chars[i];
    let is_cjk_end = matches!(ch, '。' | '！' | '？');
    let is_newline = ch == '\n';
    let is_ascii_end = matches!(ch, '.' | '!' | '?')
      && (i == 0 || !(chars[i - 1].is_ascii_alphanumeric() || chars[i - 1] == '_'))
      && (i + 1 == chars.len() || chars[i + 1].is_whitespace());
    if is_cjk_end || is_newline || is_ascii_end {
      let end = if is_newline { i } else { i + 1 };
      let seg: String = chars[start..end].iter().collect();
      if !seg.trim().is_empty() {
        raw_sents.push(seg.trim().to_string());
      }
      i += 1;
      while i < chars.len() && chars[i].is_whitespace() {
        i += 1;
      }
      start = i;
    } else {
      i += 1;
    }
  }
  if start < chars.len() {
    let seg: String = chars[start..].iter().collect();
    if !seg.trim().is_empty() {
      raw_sents.push(seg.trim().to_string());
    }
  }

  let mut parsed = Vec::new();
  for sent in raw_sents {
    let mut doc_ids = BTreeSet::new();
    let mut clean = String::with_capacity(sent.len());
    let s_chars: Vec<char> = sent.chars().collect();
    let mut k = 0;
    while k < s_chars.len() {
      if s_chars[k] == '[' {
        let mut m = k + 1;
        while m < s_chars.len()
          && (s_chars[m].is_ascii_digit() || s_chars[m] == ',' || s_chars[m].is_whitespace())
        {
          m += 1;
        }
        if m > k + 1 && m < s_chars.len() && s_chars[m] == ']' {
          let inner: String = s_chars[(k + 1)..m].iter().collect();
          let mut parsed_any = false;
          for tok in inner.split(',') {
            if let Ok(id) = tok.trim().parse::<usize>() {
              doc_ids.insert(id);
              parsed_any = true;
            }
          }
          if parsed_any {
            k = m + 1;
            continue;
          }
        }
      }
      clean.push(s_chars[k]);
      k += 1;
    }
    let clean_trimmed =
      clean.trim().trim_matches(|c: char| matches!(c, ' ' | '。' | '！' | '？' | '.' | '!' | '?'));
    if clean_trimmed.chars().count() >= 5 {
      parsed.push((clean_trimmed.to_string(), doc_ids.into_iter().collect()));
    }
  }
  parsed
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlceCitationReport {
  pub n_sentences: usize,
  pub total_citations: usize,
  pub citation_recall: f64,
  pub citation_precision: f64,
  pub citation_f1: f64,
  pub phantom_count: usize,
  pub redundant_count: usize,
  pub uncited_count: usize,
}

/// Gao et al. (EMNLP 2023) leave-one-out ALCE citation recall & precision auditor.
pub fn verify_alce_citations<F>(
  answer: &str,
  passages: &[&str],
  mut entails_fn: F,
) -> AlceCitationReport
where
  F: FnMut(&str, &str) -> bool,
{
  let parsed = parse_sentence_citations(answer);
  if parsed.is_empty() {
    return AlceCitationReport {
      n_sentences: 0,
      total_citations: 0,
      citation_recall: 0.0,
      citation_precision: 0.0,
      citation_f1: 0.0,
      phantom_count: 0,
      redundant_count: 0,
      uncited_count: 0,
    };
  }

  let mut recall_hits = 0_usize;
  let mut total_citations = 0_usize;
  let mut valid_citations = 0_usize;
  let mut phantom_count = 0_usize;
  let mut redundant_count = 0_usize;
  let mut uncited_count = 0_usize;

  let subset_text = |ids: &[usize]| -> String {
    ids
      .iter()
      .filter_map(
        |&cid| {
          if cid >= 1 && cid <= passages.len() { Some(passages[cid - 1]) } else { None }
        },
      )
      .collect::<Vec<_>>()
      .join("\n")
  };

  for (claim, doc_ids) in &parsed {
    if doc_ids.is_empty() {
      uncited_count += 1;
      continue;
    }
    let union_txt = subset_text(doc_ids);
    let union_entails = !union_txt.is_empty() && entails_fn(&union_txt, claim);
    if union_entails {
      recall_hits += 1;
    }
    for &cid in doc_ids {
      total_citations += 1;
      if cid < 1 || cid > passages.len() || !union_entails {
        phantom_count += 1;
      } else if doc_ids.len() == 1 {
        valid_citations += 1;
      } else {
        let without_cid: Vec<usize> = doc_ids.iter().copied().filter(|&x| x != cid).collect();
        let rem_txt = subset_text(&without_cid);
        if !entails_fn(&rem_txt, claim) {
          valid_citations += 1;
        } else {
          redundant_count += 1;
        }
      }
    }
  }

  let rec = (recall_hits as f64) / (parsed.len() as f64);
  let prec =
    if total_citations > 0 { (valid_citations as f64) / (total_citations as f64) } else { 0.0 };
  let f1 = if prec + rec > 1e-12 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };

  AlceCitationReport {
    n_sentences: parsed.len(),
    total_citations,
    citation_recall: rec,
    citation_precision: prec,
    citation_f1: f1,
    phantom_count,
    redundant_count,
    uncited_count,
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RagPrescription {
  FixChunkerOrRetriever,
  AddCrossEncoderReranker,
  TightenGroundingDecoding,
  FixQueryIntentRouting,
  FixCitationBinding,
  HealthyPass,
}

/// Automated decoupled root-cause prescription from the RAG Quartet + ALCE Citation F1.
pub fn diagnose_rag_quartet(
  context_precision: f64,
  context_recall: f64,
  faithfulness: f64,
  answer_relevance: f64,
  citation_f1: f64,
) -> RagPrescription {
  if context_recall < 0.65 {
    RagPrescription::FixChunkerOrRetriever
  } else if context_precision < 0.65 {
    RagPrescription::AddCrossEncoderReranker
  } else if faithfulness < 0.70 {
    RagPrescription::TightenGroundingDecoding
  } else if answer_relevance < 0.70 {
    RagPrescription::FixQueryIntentRouting
  } else if citation_f1 < 0.75 {
    RagPrescription::FixCitationBinding
  } else {
    RagPrescription::HealthyPass
  }
}

// ---------------------------------------------------------------------------
// Ch06 Part B: Zhang-Shasha Ordered Tree Edit Distance (TEDS) & IoU / GIoU
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableNode {
  pub tag: String,
  pub colspan: usize,
  pub rowspan: usize,
  pub text: String,
  pub children: Vec<TableNode>,
}

impl TableNode {
  pub fn new(tag: &str, colspan: usize, rowspan: usize) -> Self {
    Self { tag: tag.to_string(), colspan, rowspan, text: String::new(), children: Vec::new() }
  }
}

fn parse_span_attr(attrs: &str, attr_name: &str) -> usize {
  let lower = attrs.to_ascii_lowercase();
  let needle = format!("{attr_name}=");
  let Some(pos) = lower.find(&needle) else {
    return 1;
  };
  let after = attrs[pos + needle.len()..].trim_start();
  let digits: String =
    after.trim_start_matches(['"', '\'']).chars().take_while(|c| c.is_ascii_digit()).collect();
  digits.parse::<usize>().ok().filter(|&v| v >= 1).unwrap_or(1)
}

/// Minimal HTML table DOM parser canonicalizing `thead`/`tbody` and `th -> td` with `colspan`/`rowspan`.
pub fn parse_html_table(html: &str) -> TableNode {
  let lower = html.to_ascii_lowercase();
  let scoped = if let Some(s) = lower.find("<table")
    && let Some(e_rel) = lower[s..].find("</table>")
  {
    &html[s..s + e_rel + "</table>".len()]
  } else {
    html
  };

  let mut stack: Vec<TableNode> = vec![TableNode::new("root", 1, 1)];
  let mut i = 0;
  let bytes = scoped.as_bytes();

  while i < bytes.len() {
    if bytes[i] == b'<' {
      let Some(close_rel) = scoped[i..].find('>') else {
        break;
      };
      let tag_body = scoped[i + 1..i + close_rel].trim();
      i += close_rel + 1;
      if tag_body.is_empty() || tag_body.starts_with('!') || tag_body.starts_with('?') {
        continue;
      }
      if let Some(end_raw) = tag_body.strip_prefix('/') {
        let end_tag = end_raw.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
        let target = if end_tag == "th" { "td" } else { end_tag.as_str() };
        if matches!(target, "table" | "tr" | "td")
          && stack.len() > 1
          && stack.last().is_some_and(|n| n.tag == target)
          && let Some(mut finished) = stack.pop()
        {
          finished.text = finished.text.split_whitespace().collect::<Vec<_>>().join(" ");
          if let Some(parent) = stack.last_mut() {
            parent.children.push(finished);
          }
        }
      } else {
        let self_closing = tag_body.ends_with('/');
        let clean_body = tag_body.trim_end_matches('/');
        let mut parts = clean_body.splitn(2, char::is_whitespace);
        let raw_tag = parts.next().unwrap_or("").to_ascii_lowercase();
        let attrs = parts.next().unwrap_or("");
        if matches!(raw_tag.as_str(), "thead" | "tbody") {
          continue;
        }
        let canon_tag = if raw_tag == "th" { "td" } else { raw_tag.as_str() };
        if matches!(canon_tag, "table" | "tr" | "td") {
          let cs = parse_span_attr(attrs, "colspan");
          let rs = parse_span_attr(attrs, "rowspan");
          let node = TableNode::new(canon_tag, cs, rs);
          if self_closing {
            if let Some(parent) = stack.last_mut() {
              parent.children.push(node);
            }
          } else {
            stack.push(node);
          }
        }
      }
    } else {
      let next_lt = scoped[i..].find('<').map_or(scoped.len(), |r| i + r);
      let data = &scoped[i..next_lt];
      if stack.len() > 1
        && let Some(top) = stack.last_mut()
        && top.tag == "td"
      {
        top.text.push_str(data);
      }
      i = next_lt;
    }
  }

  while stack.len() > 1 {
    if let Some(mut finished) = stack.pop() {
      finished.text = finished.text.split_whitespace().collect::<Vec<_>>().join(" ");
      if let Some(parent) = stack.last_mut() {
        parent.children.push(finished);
      }
    }
  }

  if let Some(root) = stack.into_iter().next() {
    if let Some(tbl) = root.children.iter().find(|c| c.tag == "table") {
      return tbl.clone();
    }
    return TableNode {
      tag: "table".to_string(),
      colspan: 1,
      rowspan: 1,
      text: String::new(),
      children: root.children,
    };
  }
  TableNode::new("table", 1, 1)
}

/// Unicode character-level normalized Levenshtein distance in `[0.0, 1.0]`.
pub fn normalized_levenshtein_distance(a: &str, b: &str) -> f64 {
  if a == b {
    return 0.0;
  }
  let ca: Vec<char> = a.chars().collect();
  let cb: Vec<char> = b.chars().collect();
  let la = ca.len();
  let lb = cb.len();
  if la.max(lb) == 0 {
    return 0.0;
  }
  let mut prev: Vec<usize> = (0..=lb).collect();
  let mut curr = vec![0_usize; lb + 1];
  for (i, &ch_a) in ca.iter().enumerate() {
    curr[0] = i + 1;
    for (j, &ch_b) in cb.iter().enumerate() {
      let cost = usize::from(ch_a != ch_b);
      curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
    }
    std::mem::swap(&mut prev, &mut curr);
  }
  (prev[lb] as f64) / (la.max(lb) as f64)
}

fn node_sub_cost(u: &TableNode, v: &TableNode, structure_only: bool) -> f64 {
  if u.tag != v.tag || u.colspan != v.colspan || u.rowspan != v.rowspan {
    return 1.0;
  }
  if !structure_only && u.tag == "td" {
    return normalized_levenshtein_distance(&u.text, &v.text);
  }
  0.0
}

fn index_postorder(root: &TableNode) -> (Vec<&TableNode>, Vec<usize>, Vec<usize>) {
  fn dfs<'a>(
    node: &'a TableNode,
    nodes: &mut Vec<&'a TableNode>,
    l_leaf: &mut Vec<usize>,
    keyroots: &mut BTreeSet<usize>,
  ) -> usize {
    let child_indices: Vec<usize> =
      node.children.iter().map(|ch| dfs(ch, nodes, l_leaf, keyroots)).collect();
    let my_idx = nodes.len();
    nodes.push(node);
    let first_leaf = child_indices.first().map_or(my_idx, |&c0| l_leaf[c0]);
    l_leaf.push(first_leaf);
    for &c_idx in child_indices.iter().skip(1) {
      keyroots.insert(c_idx);
    }
    my_idx
  }

  let mut nodes = Vec::new();
  let mut l_leaf = Vec::new();
  let mut keyroots = BTreeSet::new();
  let root_idx = dfs(root, &mut nodes, &mut l_leaf, &mut keyroots);
  keyroots.insert(root_idx);
  (nodes, l_leaf, keyroots.into_iter().collect())
}

/// Exact Zhang-Shasha (1989) ordered Tree Edit Distance returning `(distance, |T_a|, |T_b|)`.
pub fn zhang_shasha_ted(
  root_a: &TableNode,
  root_b: &TableNode,
  structure_only: bool,
) -> (f64, usize, usize) {
  let (nodes1, l1, kr1) = index_postorder(root_a);
  let (nodes2, l2, kr2) = index_postorder(root_b);
  let n1 = nodes1.len();
  let n2 = nodes2.len();
  let mut treedist = vec![vec![0.0_f64; n2]; n1];

  for &x in &kr1 {
    let lx = l1[x];
    let m = x - lx + 1;
    for &y in &kr2 {
      let ly = l2[y];
      let n = y - ly + 1;
      let mut fd = vec![vec![0.0_f64; n + 1]; m + 1];
      for a in 1..=m {
        fd[a][0] = fd[a - 1][0] + 1.0;
      }
      for b in 1..=n {
        fd[0][b] = fd[0][b - 1] + 1.0;
      }
      for a in 1..=m {
        let i = lx + a - 1;
        for b in 1..=n {
          let j = ly + b - 1;
          let del_c = fd[a - 1][b] + 1.0;
          let ins_c = fd[a][b - 1] + 1.0;
          if l1[i] == lx && l2[j] == ly {
            let sub_c = fd[a - 1][b - 1] + node_sub_cost(nodes1[i], nodes2[j], structure_only);
            let best = del_c.min(ins_c).min(sub_c);
            fd[a][b] = best;
            treedist[i][j] = best;
          } else {
            let p = l1[i] - lx;
            let q = l2[j] - ly;
            fd[a][b] = del_c.min(ins_c).min(fd[p][q] + treedist[i][j]);
          }
        }
      }
    }
  }
  (treedist[n1 - 1][n2 - 1], n1, n2)
}

/// Zhong et al. (ECCV 2020) `TEDS = 1 - TED(T_pred, T_gt) / max(|T_pred|, |T_gt|)`.
pub fn compute_teds(pred_html: &str, gt_html: &str, structure_only: bool) -> f64 {
  let t_pred = parse_html_table(pred_html);
  let t_gt = parse_html_table(gt_html);
  let (dist, n1, n2) = zhang_shasha_ted(&t_pred, &t_gt, structure_only);
  (1.0 - dist / (n1.max(n2).max(1) as f64)).max(0.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TableBaselineMetrics {
  pub grid_coord_em: f64,
  pub bag_token_f1: f64,
}

fn cell_tokens(text: &str) -> Vec<String> {
  let chars: Vec<char> = text.chars().collect();
  let mut toks = Vec::new();
  let mut i = 0;
  while i < chars.len() {
    let ch = chars[i];
    if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '%') {
      let start = i;
      i += 1;
      while i < chars.len()
        && (chars[i].is_ascii_alphanumeric() || matches!(chars[i], '.' | '-' | '%'))
      {
        i += 1;
      }
      toks.push(chars[start..i].iter().collect());
    } else if ('\u{4E00}'..='\u{9FFF}').contains(&ch) {
      toks.push(ch.to_string());
      i += 1;
    } else {
      i += 1;
    }
  }
  toks
}

/// Baseline Grid-Coordinate Exact Match and Bag-of-Tokens F1 contrasting TEDS blindspots.
pub fn naive_grid_em_and_token_f1(pred_html: &str, gt_html: &str) -> TableBaselineMetrics {
  let tp = parse_html_table(pred_html);
  let tg = parse_html_table(gt_html);

  let flat_grid = |t: &TableNode| -> Vec<(usize, usize, String)> {
    let mut coords = Vec::new();
    for (r_idx, row) in t.children.iter().enumerate() {
      let mut c_cur = 0;
      for cell in &row.children {
        coords.push((r_idx, c_cur, cell.text.clone()));
        c_cur += cell.colspan;
      }
    }
    coords
  };

  let gp = flat_grid(&tp);
  let gg = flat_grid(&tg);
  let map_p: HashMap<(usize, usize), &str> =
    gp.iter().map(|(r, c, s)| ((*r, *c), s.as_str())).collect();
  let map_g: HashMap<(usize, usize), &str> =
    gg.iter().map(|(r, c, s)| ((*r, *c), s.as_str())).collect();
  let all_keys: HashSet<(usize, usize)> = map_p.keys().chain(map_g.keys()).copied().collect();
  let matches = all_keys.iter().filter(|k| map_p.get(k) == map_g.get(k)).count();
  let grid_coord_em = (matches as f64) / (all_keys.len().max(1) as f64);

  let joined_p = gp.iter().map(|x| x.2.as_str()).collect::<Vec<_>>().join(" ");
  let joined_g = gg.iter().map(|x| x.2.as_str()).collect::<Vec<_>>().join(" ");
  let toks_p = cell_tokens(&joined_p);
  let toks_g = cell_tokens(&joined_g);
  let mut counts_g: HashMap<&str, usize> = HashMap::new();
  for tk in &toks_g {
    *counts_g.entry(tk.as_str()).or_insert(0) += 1;
  }
  let mut overlap = 0_usize;
  for tk in &toks_p {
    if let Some(cnt) = counts_g.get_mut(tk.as_str())
      && *cnt > 0
    {
      *cnt -= 1;
      overlap += 1;
    }
  }
  let bag_token_f1 = if toks_p.is_empty() || toks_g.is_empty() || overlap == 0 {
    0.0
  } else {
    let prec = (overlap as f64) / (toks_p.len() as f64);
    let rec = (overlap as f64) / (toks_g.len() as f64);
    2.0 * prec * rec / (prec + rec)
  };
  TableBaselineMetrics { grid_coord_em, bag_token_f1 }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BboxMetrics {
  pub iou: f64,
  pub giou: f64,
}

/// 2D Bounding-Box `IoU` and Generalized `GIoU` (Rezatofighi et al., CVPR 2019).
pub fn compute_iou_and_giou(box_a: [f64; 4], box_b: [f64; 4]) -> BboxMetrics {
  let (ax1, ay1, ax2, ay2) = (
    box_a[0].min(box_a[2]),
    box_a[1].min(box_a[3]),
    box_a[0].max(box_a[2]),
    box_a[1].max(box_a[3]),
  );
  let (bx1, by1, bx2, by2) = (
    box_b[0].min(box_b[2]),
    box_b[1].min(box_b[3]),
    box_b[0].max(box_b[2]),
    box_b[1].max(box_b[3]),
  );

  let area_a = (ax2 - ax1).max(0.0) * (ay2 - ay1).max(0.0);
  let area_b = (bx2 - bx1).max(0.0) * (by2 - by1).max(0.0);
  let inter = (ax2.min(bx2) - ax1.max(bx1)).max(0.0) * (ay2.min(by2) - ay1.max(by1)).max(0.0);
  let union = area_a + area_b - inter;
  let iou = if union > 1e-12 { inter / union } else { 0.0 };

  let area_c = (ax2.max(bx2) - ax1.min(bx1)).max(0.0) * (ay2.max(by2) - ay1.min(by1)).max(0.0);
  let giou = if area_c > 1e-12 { iou - (area_c - union) / area_c } else { iou };
  BboxMetrics { iou, giou }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_retrieval_chunker_and_alce_truth_table() {
    let expected_ndcg = (1.0 + 7.0 / 3.0_f64.log2()) / (7.0 + 1.0 / 3.0_f64.log2());
    assert!((ndcg_at_k(&[1.0, 3.0, 0.0], &[3.0, 1.0, 0.0], 3) - expected_ndcg).abs() < 1e-12);
    assert!((context_precision_at_k(&[0, 1, 1], None) - (7.0 / 12.0)).abs() < 1e-12);
    assert!((mrr_score(&[0, 0, 1, 1]) - (1.0 / 3.0)).abs() < 1e-12);

    let doc = "# Tantivy 检索内幕\n## BM25 打分与块压缩\n\
      Tantivy 采用 SIMD 块级倒排压缩加速查询。\n\
      ```rust\nlet score = bm25_weight * tf_norm;\nassert!(score >= 0.0);\n```\n\
      $$\\text{BM25}(q, d) = \\sum_{t \\in q} \\text{IDF}(t)$$\n\
      | 索引组件 | 延迟 |\n| :--- | :---: |\n| BlockWand | 1.2ms |\n| FastField | 0.3ms |\n";
    let naive = chunk_integrity_audit(&naive_fixed_char_chunker(doc, 110));
    let ast = chunk_integrity_audit(&structure_aware_markdown_chunker(doc, 180));
    assert!(naive.structural_damage_rate > 0.30);
    assert_eq!(ast.structural_damage_rate, 0.0);

    let passages = ["A_FACT", "B_FACT", "UNRELATED_C"];
    let ans = "需要A与B联合推导的结论 [1, 2]。仅需A支撑的结论 [1, 3]。完全虚构的结论 [3]。漏标引用的事实结论。";
    let alce = verify_alce_citations(ans, &passages, |prem, hyp| match hyp {
      "需要A与B联合推导的结论" => prem.contains("A_FACT") && prem.contains("B_FACT"),
      "仅需A支撑的结论" => prem.contains("A_FACT"),
      _ => false,
    });
    assert!((alce.citation_recall - 0.5).abs() < 1e-12);
    assert!((alce.citation_precision - 0.6).abs() < 1e-12);
    assert_eq!((alce.phantom_count, alce.redundant_count, alce.uncited_count), (1, 1, 1));
    assert_eq!(
      diagnose_rag_quartet(0.9, 0.5, 0.9, 0.9, 0.9),
      RagPrescription::FixChunkerOrRetriever
    );
  }

  #[test]
  fn test_zhang_shasha_teds_and_giou_blindspots() {
    let gt = "<table>\
      <tr><th rowspan='2'>模型</th><th colspan='2'>L4 推理指标</th></tr>\
      <tr><th>延迟</th><th>准确率</th></tr>\
      <tr><td>Qwen3-1.7B</td><td>36.2ms</td><td>85.3%</td></tr>\
      <tr><td>Qwen3-4B</td><td>413.1ms</td><td>87.5%</td></tr>\
      </table>";
    let swapped = "<table>\
      <tr><td>模型</td><td>L4 推理指标</td><td>延迟</td><td>准确率</td></tr>\
      <tr><td>Qwen3-1.7B</td><td>413.1ms</td></tr>\
      <tr><td>Qwen3-4B</td><td>87.5%</td></tr>\
      <tr><td>36.2ms</td><td>85.3%</td></tr>\
      </table>";
    let shifted = "<table>\
      <tr><th rowspan='2'>模型</th><th colspan='2'>L4 推理指标</th></tr>\
      <tr><th>延迟</th><th>准确率</th></tr>\
      <tr><td></td><td>Qwen3-1.7B</td><td>36.2ms</td><td>85.3%</td></tr>\
      <tr><td></td><td>Qwen3-4B</td><td>413.1ms</td><td>87.5%</td></tr>\
      </table>";

    assert!((compute_teds(gt, gt, false) - 1.0).abs() < 1e-12);
    let swap_teds = compute_teds(swapped, gt, false);
    let swap_base = naive_grid_em_and_token_f1(swapped, gt);
    assert!((swap_base.bag_token_f1 - 1.0).abs() < 1e-12);
    assert!(swap_teds < 0.86);

    let shift_teds = compute_teds(shifted, gt, false);
    let shift_base = naive_grid_em_and_token_f1(shifted, gt);
    assert!(shift_base.grid_coord_em < 0.35 && shift_teds > 0.80);

    let near = compute_iou_and_giou([210.0, 100.0, 310.0, 200.0], [100.0, 100.0, 200.0, 200.0]);
    let far = compute_iou_and_giou([600.0, 500.0, 700.0, 600.0], [100.0, 100.0, 200.0, 200.0]);
    assert_eq!(near.iou, 0.0);
    assert_eq!(far.iou, 0.0);
    assert!(near.giou > -0.10 && far.giou < -0.85);
  }
}
