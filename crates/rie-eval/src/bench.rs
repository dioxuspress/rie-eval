//! Offline microbenchmark & four-tier pyramid throughput/cost verification suite.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use rie_eval_core::agent::{
  StateSnapshot, ToolStep, analyze_trajectory_pathologies, evaluate_outcome_state_diff,
};
use rie_eval_core::gates::{
  CachedEvalRecord, Sha256EvalCache, evaluate_l1_deterministic_gate,
  verify_fact_and_citation_provenance,
};
use rie_eval_core::lexical::{bm25_tantivy_scores, entity_and_polarity_diff, rouge_l_f1};
use rie_eval_core::rag_teds::{compute_teds, ndcg_at_k, verify_alce_citations};
use rie_eval_core::stats::solve_davidson_bt_mle;
use rie_eval_jev::{BurnMultiAspectJev, CandleMultiAspectJev};
use serde::Serialize;
use serde_json::json;

use crate::BoxResult;
use crate::golden::{load_golden_fixture, run_full_verification};

#[derive(Debug, Clone, Serialize)]
pub struct KernelTiming {
  pub iterations: usize,
  pub total_ms: f64,
  pub mean_us: f64,
  pub throughput_per_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GoldenParityDigest {
  pub fixture_export_backend: String,
  pub fixture_sha256: String,
  pub fixture_file_sha256: String,
  pub candle_calibrated_prob_max_err: f32,
  pub burn_calibrated_prob_max_err: f32,
  pub candle_vs_burn_prob_max_err: f32,
  pub davidson_bt_theta_max_err: f64,
  pub davidson_bt_elo_max_err: f64,
  pub pass_k_max_abs_err: f64,
  pub kappa_abs_err: f64,
  pub krippendorff_ordinal_abs_err: f64,
  pub psi_minus_jeffreys_abs_err: f64,
  pub cascade_kappa: f64,
  pub cascade_cache_hits: usize,
  pub cascade_all_tiers_matched: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct PyramidEconomics10k {
  pub total_eval_items: usize,
  pub monolithic_all_l3b_cost_usd: f64,
  pub monolithic_wall_sec_c32: f64,
  pub four_tier_pyramid_cost_usd: f64,
  pub four_tier_wall_sec_c32: f64,
  pub cost_reduction_ratio: f64,
  pub speedup_ratio: f64,
  pub l3b_escalation_share_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct OfflineBenchReport {
  pub verify_only: bool,
  pub all_gates_passed: bool,
  pub golden_parity: GoldenParityDigest,
  pub l1_gate_and_provenance: KernelTiming,
  pub sha256_cache_hit: KernelTiming,
  pub l2_lexical_bm25_polarity: KernelTiming,
  pub l3a_candle_jev_batch16: KernelTiming,
  pub l3a_burn_flex_jev_batch16: KernelTiming,
  pub davidson_bt_mle_132_matches: KernelTiming,
  pub rag_alce_and_teds: KernelTiming,
  pub agent_pathology_and_outcome_diff: KernelTiming,
  pub pyramid_10k_economics: PyramidEconomics10k,
}

fn finish_timing(iterations: usize, elapsed_secs: f64, items_per_iter: usize) -> KernelTiming {
  let total_items = (iterations * items_per_iter).max(1) as f64;
  let secs = elapsed_secs.max(1e-9);
  KernelTiming {
    iterations,
    total_ms: (secs * 1e3 * 1000.0).round() / 1000.0,
    mean_us: (secs * 1e6 / total_items * 1000.0).round() / 1000.0,
    throughput_per_sec: (total_items / secs * 10.0).round() / 10.0,
  }
}

/// Analytical 10,000-item four-tier short-circuit cost & wall-clock latency projection (concurrency=32).
pub fn simulate_four_tier_pyramid_10k() -> PyramidEconomics10k {
  let n_req = 10_000.0_f64;
  let (l1_cost, l1_ms, l1_reject) = (0.0, 0.45, 0.120);
  let (l2_cost, l2_ms, l2_cond_reject) = (0.000_015, 2.80, 0.100);
  let (l3a_cost, l3a_ms, l3a_gray) = (0.000_040, 4.20, 0.160);
  let (l3b_cost, l3b_ms) = (0.006_500, 1_850.0);

  let mono_cost = n_req * l3b_cost;
  let mono_wall = (n_req * l3b_ms / 1000.0) / 32.0;

  let survive_l1 = n_req * (1.0 - l1_reject);
  let survive_l2 = survive_l1 * (1.0 - l2_cond_reject);
  let escalated_l3b = survive_l2 * l3a_gray;

  let pyr_cost =
    n_req * l1_cost + survive_l1 * l2_cost + survive_l2 * l3a_cost + escalated_l3b * l3b_cost;
  let pyr_wall =
    (n_req * l1_ms + survive_l1 * l2_ms + survive_l2 * l3a_ms + escalated_l3b * l3b_ms)
      / 1000.0
      / 32.0;

  PyramidEconomics10k {
    total_eval_items: 10_000,
    monolithic_all_l3b_cost_usd: (mono_cost * 100.0).round() / 100.0,
    monolithic_wall_sec_c32: (mono_wall * 100.0).round() / 100.0,
    four_tier_pyramid_cost_usd: (pyr_cost * 100.0).round() / 100.0,
    four_tier_wall_sec_c32: (pyr_wall * 100.0).round() / 100.0,
    cost_reduction_ratio: ((mono_cost / pyr_cost) * 100.0).round() / 100.0,
    speedup_ratio: ((mono_wall / pyr_wall) * 100.0).round() / 100.0,
    l3b_escalation_share_pct: ((100.0 * escalated_l3b / n_req) * 100.0).round() / 100.0,
  }
}

/// Run the full offline parity + microbenchmark suite against the bundled or custom golden fixture.
pub async fn run_offline_benchmark_suite(
  fixture_path: &Path,
  iterations_override: Option<usize>,
  verify_only: bool,
) -> BoxResult<OfflineBenchReport> {
  let verification = run_full_verification(fixture_path).await?;
  let (bundle, _) = load_golden_fixture(fixture_path)?;

  let scale = if verify_only { 1_usize } else { 10_usize };
  let base_fast = iterations_override.unwrap_or(500 * scale);
  let base_tensor = iterations_override.unwrap_or(100 * scale);
  let base_bt = iterations_override.unwrap_or(40 * scale);
  let base_mid = iterations_override.unwrap_or(150 * scale);

  // 1. L1 strict schema + unit-aware provenance
  let src_doc = "On NVIDIA L4 baseline latency is 20.0 ms, optimized 4.0 ms, L2 cache 49,152 KiB.";
  let cand_json = r#"{"answer":"Latency fell from 20.0 ms to 4.0 ms with 49,152 KiB cache.","sql_query":"SELECT 1","citations":[1]}"#;
  let prov_answer = "Latency fell from 20.0 ms to 4.0 ms (5.0x [1]) with 48 MiB cache.";
  let t0 = Instant::now();
  for _ in 0..base_fast {
    let v = evaluate_l1_deterministic_gate(black_box(src_doc), black_box(cand_json));
    let p = verify_fact_and_citation_provenance(black_box(prov_answer), &[src_doc], &["CANARY"]);
    black_box((v.passed, p.passed));
  }
  let l1_gate_and_provenance = finish_timing(base_fast, t0.elapsed().as_secs_f64(), 1);

  // 2. SHA-256 content-addressed cache hit
  let cache = Sha256EvalCache::new("rie-eval-bench");
  let key0 = cache.compute_key(src_doc, cand_json);
  cache.insert(
    key0,
    CachedEvalRecord {
      passed: true,
      calibrated_prob: Some(0.97),
      origin_tier: "L3A_ConformalPass".to_string(),
      reason: "ok".to_string(),
    },
  )?;
  let cache_iters = base_fast * 4;
  let t1 = Instant::now();
  for _ in 0..cache_iters {
    let k = cache.compute_key(black_box(src_doc), black_box(cand_json));
    let hit = cache.get(&k)?;
    black_box(hit.is_some());
  }
  let sha256_cache_hit = finish_timing(cache_iters, t1.elapsed().as_secs_f64(), 1);

  // 3. L2 BM25 + ROUGE-L + Entity/Polarity Diff
  let docs = [
    "tantivy bm25 scorer uses block max wand pruning on postings",
    "vllm blockpool lru cache manages kv blocks on gpu",
    "tantivy indexwriter commits immutable segments and bm25 fieldnorm",
  ];
  let ref_sent = "生产环境严禁关闭 TLS 双向认证，最低版本 TLSv1.3。";
  let cand_sent = "生产环境必须开启 TLS 双向认证，最低版本 TLSv1.3。";
  let t2 = Instant::now();
  for _ in 0..base_mid {
    let bm = bm25_tantivy_scores(black_box("tantivy bm25"), &docs, 1.2, 0.75);
    let rl = rouge_l_f1(black_box(cand_sent), black_box(ref_sent), 1.0);
    let ep = entity_and_polarity_diff(black_box(ref_sent), black_box(cand_sent));
    black_box((bm[0], rl, ep.passed));
  }
  let l2_lexical_bm25_polarity = finish_timing(base_mid, t2.elapsed().as_secs_f64(), 1);

  // 4. L3A Candle 0.11 & Burn 0.22.1 Flex multi-aspect Jev (batch=16)
  let jfx = &bundle.jev_mlp_model;
  let candle_jev = CandleMultiAspectJev::from_fixture(jfx)?;
  let burn_jev = BurnMultiAspectJev::from_fixture(jfx)?;
  let _ = candle_jev.forward_batch(&jfx.x_samples, jfx.d_in)?;
  let _ = burn_jev.forward_calibrated_probs(&jfx.x_samples)?;

  let t3 = Instant::now();
  for _ in 0..base_tensor {
    let out = candle_jev.forward_batch(black_box(&jfx.x_samples), jfx.d_in)?;
    black_box(out.calibrated_probs[0]);
  }
  let l3a_candle_jev_batch16 =
    finish_timing(base_tensor, t3.elapsed().as_secs_f64(), jfx.x_samples.len());

  let t4 = Instant::now();
  for _ in 0..base_tensor {
    let out = burn_jev.forward_calibrated_probs(black_box(&jfx.x_samples))?;
    black_box(out[0]);
  }
  let l3a_burn_flex_jev_batch16 =
    finish_timing(base_tensor, t4.elapsed().as_secs_f64(), jfx.x_samples.len());

  // 5. Davidson-Bradley-Terry MLE (4 models, 132 matches with ties)
  let btf = &bundle.davidson_bt_arena;
  let t5 = Instant::now();
  for _ in 0..base_bt {
    let sol = solve_davidson_bt_mle(btf.num_models, black_box(&btf.matches), btf.l2_reg)?;
    black_box(sol.tie_nu);
  }
  let davidson_bt_mle_132_matches = finish_timing(base_bt, t5.elapsed().as_secs_f64(), 1);

  // 6. RAG nDCG + ALCE + Zhang-Shasha TEDS
  let gt_tbl = "<table><tr><th rowspan='2'>模型</th><th colspan='2'>L4 推理指标</th></tr>\
    <tr><th>延迟</th><th>准确率</th></tr>\
    <tr><td>Qwen3-1.7B</td><td>36.2ms</td><td>85.3%</td></tr>\
    <tr><td>Qwen3-4B</td><td>413.1ms</td><td>87.5%</td></tr></table>";
  let pred_tbl = "<table><tr><td>模型</td><td>L4 推理指标</td><td>延迟</td><td>准确率</td></tr>\
    <tr><td>Qwen3-1.7B</td><td>413.1ms</td></tr>\
    <tr><td>Qwen3-4B</td><td>87.5%</td></tr>\
    <tr><td>36.2ms</td><td>85.3%</td></tr></table>";
  let passages = ["A_FACT", "B_FACT", "UNRELATED_C"];
  let alce_ans = "需要A与B联合推导的结论 [1, 2]。仅需A支撑的结论 [1, 3]。";
  let t6 = Instant::now();
  for _ in 0..base_mid {
    let score = compute_teds(black_box(pred_tbl), black_box(gt_tbl), false);
    let nd = ndcg_at_k(&[1.0, 3.0, 0.0], &[3.0, 1.0, 0.0], 3);
    let alce = verify_alce_citations(alce_ans, &passages, |p, h| {
      if h.contains('B') {
        p.contains("A_FACT") && p.contains("B_FACT")
      } else {
        p.contains("A_FACT")
      }
    });
    black_box((score, nd, alce.citation_f1));
  }
  let rag_alce_and_teds = finish_timing(base_mid, t6.elapsed().as_secs_f64(), 1);

  // 7. Agent trajectory pathology FSM + Outcome State Diff
  let steps = vec![
    ToolStep {
      step: 1,
      tool: "query_sql".into(),
      args: json!({"sql": "SELECT * FROM orders"}),
      ok: true,
    },
    ToolStep {
      step: 2,
      tool: "query_sql".into(),
      args: json!({"sql": "SELECT * FROM tickets"}),
      ok: true,
    },
    ToolStep {
      step: 3,
      tool: "exec_sql_write".into(),
      args: json!({"sql": "INSERT INTO refunds VALUES ('ORD-8821', 120.0)"}),
      ok: true,
    },
    ToolStep {
      step: 4,
      tool: "exec_sql_write".into(),
      args: json!({"sql": "UPDATE tickets SET status='resolved_capped'"}),
      ok: true,
    },
  ];
  let snap = StateSnapshot {
    tables: BTreeMap::from([(
      "tickets".to_string(),
      vec![json!({"ticket_id": "TKT-501", "status": "resolved_capped"})],
    )]),
    files: BTreeMap::from([("test_conformal.py".to_string(), "assert True".to_string())]),
  };
  let exp_tables = snap.tables.clone();
  let t7 = Instant::now();
  for _ in 0..base_mid {
    let p = analyze_trajectory_pathologies(black_box(&steps), 4)?;
    let d = evaluate_outcome_state_diff(&snap, &snap, &exp_tables, &BTreeMap::new(), &p)?;
    black_box(d.passed);
  }
  let agent_pathology_and_outcome_diff = finish_timing(base_mid, t7.elapsed().as_secs_f64(), 1);

  let golden_parity = GoldenParityDigest {
    fixture_export_backend: verification.fixture_export_backend,
    fixture_sha256: verification.fixture_sha256,
    fixture_file_sha256: verification.fixture_file_sha256,
    candle_calibrated_prob_max_err: verification
      .jev_dual_engine_parity
      .candle_calibrated_prob_max_err,
    burn_calibrated_prob_max_err: verification.jev_dual_engine_parity.burn_calibrated_prob_max_err,
    candle_vs_burn_prob_max_err: verification.jev_dual_engine_parity.candle_vs_burn_prob_max_err,
    davidson_bt_theta_max_err: verification.davidson_bt_theta_max_err,
    davidson_bt_elo_max_err: verification.davidson_bt_elo_max_err,
    pass_k_max_abs_err: verification.pass_k_max_abs_err,
    kappa_abs_err: verification.kappa_abs_err,
    krippendorff_ordinal_abs_err: verification.krippendorff_ordinal_abs_err,
    psi_minus_jeffreys_abs_err: verification.psi_minus_jeffreys_abs_err,
    cascade_kappa: verification.cascade_audit.cohens_kappa,
    cascade_cache_hits: verification.cascade_audit.cache_hits,
    cascade_all_tiers_matched: verification.cascade_audit.all_expected_tiers_matched,
  };

  let all_gates_passed = golden_parity.candle_calibrated_prob_max_err < 1e-6
    && golden_parity.burn_calibrated_prob_max_err < 1e-6
    && golden_parity.davidson_bt_theta_max_err < 1e-9
    && golden_parity.pass_k_max_abs_err < 1e-12
    && golden_parity.krippendorff_ordinal_abs_err < 1e-12
    && golden_parity.psi_minus_jeffreys_abs_err < 1e-12
    && golden_parity.cascade_all_tiers_matched
    && golden_parity.cascade_cache_hits == 1
    && golden_parity.cascade_kappa >= 0.99;

  Ok(OfflineBenchReport {
    verify_only,
    all_gates_passed,
    golden_parity,
    l1_gate_and_provenance,
    sha256_cache_hit,
    l2_lexical_bm25_polarity,
    l3a_candle_jev_batch16,
    l3a_burn_flex_jev_batch16,
    davidson_bt_mle_132_matches,
    rag_alce_and_teds,
    agent_pathology_and_outcome_diff,
    pyramid_10k_economics: simulate_four_tier_pyramid_10k(),
  })
}
