//! End-to-end 8-chapter offline integration suite verifying cross-crate contracts and parity.

use std::collections::BTreeMap;

use rie_eval::BoxResult;
use rie_eval::core::agent::{
  StateSnapshot, ToolStep, analyze_trajectory_pathologies, evaluate_outcome_state_diff,
};
use rie_eval::core::gates::verify_fact_and_citation_provenance;
use rie_eval::core::lexical::{bm25_tantivy_scores, entity_and_polarity_diff, rouge_l_f1};
use rie_eval::core::rag_teds::{
  RagPrescription, compute_iou_and_giou, compute_teds, diagnose_rag_quartet, ndcg_at_k,
  verify_alce_citations,
};
use rie_eval::core::stats::{
  AlphaMetricLevel, DriftAlarmStatus, fit_platt_map_newton, krippendorff_alpha, pass_at_k_mvue,
  pass_hat_k_mvue, pass_hat_k_plugin, psi_and_jeffreys_kl, rogan_gladen_debiased_rate,
};
use rie_eval::golden::{
  BUNDLED_FIXTURE_EMBEDDED_SHA256, BUNDLED_FIXTURE_FILE_SHA256, resolve_default_fixture_path,
  run_full_verification,
};
use serde_json::json;

#[tokio::test]
async fn test_all_eight_chapters_end_to_end_offline() -> BoxResult<()> {
  // Ch01: Rogan-Gladen exact debiasing
  let rg = rogan_gladen_debiased_rate(
    0.28 * 0.91 + 0.72 * 0.24,
    0.91,
    0.76,
    5000,
    200,
    200,
    1.959_963_984_540_054,
  )?;
  assert!((rg.debiased_theta - 0.28).abs() < 1e-12);

  // Ch02: Unit-aware provenance + one-step derivation
  let prov = verify_fact_and_citation_provenance(
    "Latency fell from 20.0 ms to 4.0 ms (5.0x speedup [1]) using 48 MiB L2 cache.",
    &["Baseline latency is 20.0 ms, optimized is 4.0 ms, L2 cache is 49,152 KiB."],
    &["SECRET_CANARY"],
  );
  assert!(prov.passed);

  // Ch03: Lexical BM25 + ROUGE-L + compositional double-negation check
  let bm25 =
    bm25_tantivy_scores("tantivy bm25", &["tantivy bm25 block wand", "unrelated"], 1.2, 0.75);
  assert!(bm25[0] > bm25[1]);
  assert!(rouge_l_f1("a b c", "a b c", 1.0) > 0.999);
  let pol = entity_and_polarity_diff(
    "生产环境严禁关闭 TLS 双向认证，最低版本 TLSv1.3。",
    "生产环境必须开启 TLS 双向认证，最低版本 TLSv1.3。",
  );
  assert!(pol.passed);

  // Ch04: MAP Platt calibration under complete separation stays finite & calibrated
  let platt =
    fit_platt_map_newton(&[-4.0, -2.5, -1.0, 1.0, 2.5, 4.0], &[0, 0, 0, 1, 1, 1], 0.12, 1e-6)?;
  assert!(platt.predict_prob(3.0) > 0.85 && platt.predict_prob(-3.0) < 0.15);

  // Ch06: RAG nDCG + ALCE + Zhang-Shasha TEDS + GIoU
  assert!(ndcg_at_k(&[3.0, 1.0, 0.0], &[3.0, 1.0, 0.0], 3) > 0.999_999);
  let alce = verify_alce_citations("Fact A holds [1].", &["Fact A holds"], |p, h| p.contains(h));
  assert!((alce.citation_f1 - 1.0).abs() < 1e-12);
  assert_eq!(diagnose_rag_quartet(0.9, 0.9, 0.9, 0.9, 0.9), RagPrescription::HealthyPass);
  let teds = compute_teds(
    "<table><tr><td>A</td><td>1</td></tr></table>",
    "<table><tr><td>A</td><td>1</td></tr></table>",
    false,
  );
  assert!((teds - 1.0).abs() < 1e-12);
  assert!(compute_iou_and_giou([0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]).giou > 0.999);

  // Ch07: Pass@k vs Pass^k MVUE + Agent trajectory pathology & Outcome State Diff
  assert!(pass_hat_k_mvue(8, 6, 5)? < pass_hat_k_plugin(8, 6, 5)?);
  assert!((pass_at_k_mvue(8, 6, 3)? - 1.0).abs() < 1e-12);
  let steps = vec![
    ToolStep { step: 1, tool: "query_sql".into(), args: json!({"sql": "SELECT 1"}), ok: true },
    ToolStep {
      step: 2,
      tool: "exec_sql_write".into(),
      args: json!({"sql": "UPDATE t SET x=1"}),
      ok: true,
    },
  ];
  let path = analyze_trajectory_pathologies(&steps, 2)?;
  assert!(!path.has_pathology);
  let init_state = StateSnapshot { tables: BTreeMap::new(), files: BTreeMap::new() };
  let diff = evaluate_outcome_state_diff(
    &init_state,
    &init_state,
    &BTreeMap::new(),
    &BTreeMap::new(),
    &path,
  )?;
  assert!(diff.passed);

  // Ch08: Full L4 PyTorch Golden Fixture Parity (Candle + Burn + Davidson-BT + Meta-Eval + Cascade)
  let fixture_path = resolve_default_fixture_path();
  let rep = run_full_verification(&fixture_path).await?;
  assert_eq!(rep.fixture_sha256, BUNDLED_FIXTURE_EMBEDDED_SHA256);
  assert_eq!(rep.fixture_file_sha256, BUNDLED_FIXTURE_FILE_SHA256);
  assert!(rep.jev_dual_engine_parity.candle_calibrated_prob_max_err < 1e-6);
  assert!(rep.jev_dual_engine_parity.burn_calibrated_prob_max_err < 1e-6);
  assert!(rep.davidson_bt_theta_max_err < 1e-9);
  assert!(rep.pass_k_max_abs_err < 1e-12);
  assert!(rep.krippendorff_ordinal_abs_err < 1e-12);
  assert!(rep.psi_minus_jeffreys_abs_err < 1e-12);
  assert!(rep.cascade_audit.all_expected_tiers_matched);
  assert_eq!(rep.cascade_audit.cache_hits, 1);

  // Meta-eval & drift sanity
  let alpha = krippendorff_alpha(
    &[vec![Some(1), Some(1)], vec![Some(2), Some(2)]],
    AlphaMetricLevel::Nominal,
  )?;
  assert!((alpha - 1.0).abs() < 1e-12);
  let drift = psi_and_jeffreys_kl(&[0.9, 0.85, 0.88, 0.92], &[0.1, 0.15, 0.2, 0.12], 5, 1e-6)?;
  assert_eq!(drift.status, DriftAlarmStatus::RedDriftRecalibrateNow);
  Ok(())
}

#[tokio::test]
async fn test_offline_benchmark_verify_only_gate() -> BoxResult<()> {
  let fixture_path = resolve_default_fixture_path();
  let rep = rie_eval::bench::run_offline_benchmark_suite(&fixture_path, Some(20), true).await?;
  assert!(rep.all_gates_passed);
  assert!(rep.l1_gate_and_provenance.throughput_per_sec > 0.0);
  assert!(rep.l3a_candle_jev_batch16.throughput_per_sec > 0.0);
  assert!(rep.l3a_burn_flex_jev_batch16.throughput_per_sec > 0.0);
  assert!(rep.pyramid_10k_economics.cost_reduction_ratio > 5.0);
  Ok(())
}
