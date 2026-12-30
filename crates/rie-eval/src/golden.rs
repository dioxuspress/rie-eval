//! Cross-language golden fixture verification against the NVIDIA L4 PyTorch IEEE-754 FP32 ledger.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rie_eval_core::gates::sha256_hex;
use rie_eval_core::stats::{
  AlphaMetricLevel, ConformalFixture, DavidsonBtFixture, MetaEvalGoldenFixture, PassKGoldenVector,
  cohens_kappa_and_pabak, krippendorff_alpha, pass_at_k_mvue, pass_hat_k_mvue, pass_hat_k_plugin,
  psi_and_jeffreys_kl, solve_davidson_bt_mle,
};
use rie_eval_jev::{JevDualEngineParityReport, JevMlpFixture, verify_dual_engine_parity};
use serde::{Deserialize, Serialize};

use crate::BoxResult;
use crate::cascade::{
  CascadeAuditSummary, CascadeRegressionSuite, HttpL3bJudgeClient, run_four_tier_cascade_suite,
  spawn_mock_l3b_http_server,
};

/// Embedded canonical JSON digest recorded by `export_rie_eval_v1_golden.py` on NVIDIA L4.
pub const BUNDLED_FIXTURE_EMBEDDED_SHA256: &str =
  "d7e802b88d53b384b28691c2e27d19f9c966d5489ae32f1064e4ac40721aa641";

/// Raw file SHA-256 of the bundled `fixtures/rie_eval_v1_golden_fixture.json` (`63,616 B`).
pub const BUNDLED_FIXTURE_FILE_SHA256: &str =
  "858b7e68b265bfb2808a6ac7f840ebcf82e1713c0fad12122702be474e32bfef";

#[derive(Debug, Clone, Deserialize)]
pub struct GoldenFixtureBundle {
  pub version: String,
  pub export_backend: String,
  pub fixture_sha256: String,
  pub jev_mlp_model: JevMlpFixture,
  pub conformal_calibration: ConformalFixture,
  pub davidson_bt_arena: DavidsonBtFixture,
  pub pass_k_vectors: Vec<PassKGoldenVector>,
  pub meta_eval_golden: MetaEvalGoldenFixture,
  pub cascade_regression_suite: CascadeRegressionSuite,
}

#[derive(Debug, Clone, Serialize)]
pub struct RieEvalV1VerificationReport {
  pub version: String,
  pub fixture_export_backend: String,
  pub fixture_sha256: String,
  pub fixture_file_sha256: String,
  pub jev_dual_engine_parity: JevDualEngineParityReport,
  pub davidson_bt_theta_max_err: f64,
  pub davidson_bt_elo_max_err: f64,
  pub davidson_bt_nu_abs_err: f64,
  pub pass_k_max_abs_err: f64,
  pub kappa_abs_err: f64,
  pub pabak_abs_err: f64,
  pub krippendorff_nominal_abs_err: f64,
  pub krippendorff_ordinal_abs_err: f64,
  pub krippendorff_interval_abs_err: f64,
  pub psi_abs_err: f64,
  pub psi_minus_jeffreys_abs_err: f64,
  pub cascade_audit: CascadeAuditSummary,
}

fn max_abs_diff_f64(a: &[f64], b: &[f64]) -> BoxResult<f64> {
  if a.len() != b.len() {
    return Err(format!("f64 slice length mismatch: {} vs {}", a.len(), b.len()).into());
  }
  Ok(a.iter().zip(b.iter()).fold(0.0_f64, |acc, (&x, &y)| acc.max((x - y).abs())))
}

/// Resolve the default bundled golden fixture path relative to CWD or workspace root.
pub fn resolve_default_fixture_path() -> PathBuf {
  let cwd_candidate = Path::new("fixtures/rie_eval_v1_golden_fixture.json");
  if cwd_candidate.exists() {
    return cwd_candidate.to_path_buf();
  }
  let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
  let workspace_candidate = manifest_dir.join("../../fixtures/rie_eval_v1_golden_fixture.json");
  if workspace_candidate.exists() {
    return workspace_candidate;
  }
  cwd_candidate.to_path_buf()
}

/// Load and parse a `GoldenFixtureBundle`, returning `(bundle, file_sha256)`.
pub fn load_golden_fixture(fixture_path: &Path) -> BoxResult<(GoldenFixtureBundle, String)> {
  let raw = fs::read_to_string(fixture_path)?;
  let file_sha256 = sha256_hex(&raw);
  let bundle: GoldenFixtureBundle = serde_json::from_str(&raw)?;
  if bundle.fixture_sha256.len() != 64
    || !bundle.fixture_sha256.bytes().all(|b| b.is_ascii_hexdigit())
  {
    return Err("invalid fixture_sha256 format".into());
  }
  Ok((bundle, file_sha256))
}

/// Execute the full cross-language golden parity & four-tier cascade audit.
pub async fn run_full_verification(fixture_path: &Path) -> BoxResult<RieEvalV1VerificationReport> {
  let (bundle, fixture_file_sha256) = load_golden_fixture(fixture_path)?;

  // 1. Candle 0.11.0 & Burn 0.22.1 Flex multi-aspect Jev + Mondrian conformal parity
  let (candle_jev_raw, _burn_jev, jev_dual_engine_parity) =
    verify_dual_engine_parity(&bundle.jev_mlp_model, &bundle.conformal_calibration)?;
  let candle_jev = Arc::new(candle_jev_raw);

  // 2. Davidson-Bradley-Terry MLE Arena Solver
  let btf = &bundle.davidson_bt_arena;
  let bt_sol = solve_davidson_bt_mle(btf.num_models, &btf.matches, btf.l2_reg)?;
  let davidson_bt_theta_max_err = max_abs_diff_f64(&bt_sol.centered_thetas, &btf.centered_thetas)?;
  let davidson_bt_elo_max_err = max_abs_diff_f64(&bt_sol.elo_ratings, &btf.elo_ratings)?;
  let davidson_bt_nu_abs_err = (bt_sol.tie_nu - btf.tie_nu).abs();

  // 3. Pass@k & Pass^k Hypergeometric Estimators
  let mut pass_k_max_abs_err = 0.0_f64;
  for pv in &bundle.pass_k_vectors {
    let e1 = (pass_at_k_mvue(pv.n, pv.c, pv.k)? - pv.pass_at_k_mvue).abs();
    let e2 = (pass_hat_k_plugin(pv.n, pv.c, pv.k)? - pv.pass_hat_k_plugin).abs();
    let e3 = (pass_hat_k_mvue(pv.n, pv.c, pv.k)? - pv.pass_hat_k_mvue).abs();
    pass_k_max_abs_err = pass_k_max_abs_err.max(e1).max(e2).max(e3);
  }

  // 4. Cohen's kappa, PABAK, Krippendorff's alpha (missing data Matrix C), and PSI / Jeffreys KL
  let mf = &bundle.meta_eval_golden;
  let bin_m = cohens_kappa_and_pabak(&mf.binary_y_gold, &mf.binary_y_pred)?;
  let kappa_abs_err = (bin_m.cohens_kappa - mf.cohens_kappa).abs();
  let pabak_abs_err = (bin_m.pabak - mf.pabak).abs();

  let alpha_nom = krippendorff_alpha(&mf.krippendorff_matrix_c, AlphaMetricLevel::Nominal)?;
  let alpha_ord = krippendorff_alpha(&mf.krippendorff_matrix_c, AlphaMetricLevel::Ordinal)?;
  let alpha_int = krippendorff_alpha(&mf.krippendorff_matrix_c, AlphaMetricLevel::Interval)?;
  let krippendorff_nominal_abs_err = (alpha_nom - mf.alpha_nominal).abs();
  let krippendorff_ordinal_abs_err = (alpha_ord - mf.alpha_ordinal).abs();
  let expected_alpha_int = mf.alpha_interval.unwrap_or(0.849_107_142_857_143);
  let krippendorff_interval_abs_err = (alpha_int - expected_alpha_int).abs();

  let psi_rep =
    psi_and_jeffreys_kl(&mf.psi_baseline, &mf.psi_current, mf.psi_num_bins, mf.psi_eps)?;
  let psi_abs_err = (psi_rep.psi - mf.expected_psi).abs();
  let psi_minus_jeffreys_abs_err = psi_rep.psi_minus_jeffreys_abs_err;

  // 5. Tokio + Reqwest (.no_proxy()) Four-Tier Short-Circuit Cascade Audit
  let mut mock_verdicts = HashMap::new();
  for case in &bundle.cascade_regression_suite.cases {
    mock_verdicts.insert(case.case_id.clone(), case.mock_l3b_verdict);
  }
  let (endpoint, shutdown_tx) = spawn_mock_l3b_http_server(mock_verdicts).await?;
  let l3b_client = HttpL3bJudgeClient::new_local_no_proxy(endpoint)?;
  let cascade_audit = run_four_tier_cascade_suite(
    &bundle.cascade_regression_suite,
    Arc::clone(&candle_jev),
    Arc::new(bundle.jev_mlp_model.x_samples.clone()),
    bundle.jev_mlp_model.d_in,
    l3b_client,
  )
  .await?;
  let _ = shutdown_tx.send(());

  // Enforce strict cross-language parity & 100% cascade gate assertions
  if jev_dual_engine_parity.candle_raw_logits_max_err >= 1e-5
    || jev_dual_engine_parity.candle_aspect_scores_max_err >= 1e-5
    || jev_dual_engine_parity.candle_calibrated_prob_max_err >= 1e-6
    || jev_dual_engine_parity.burn_calibrated_prob_max_err >= 1e-6
    || jev_dual_engine_parity.conformal_tau_low_err >= 1e-12
    || jev_dual_engine_parity.conformal_tau_high_err >= 1e-12
    || davidson_bt_theta_max_err >= 1e-9
    || davidson_bt_elo_max_err >= 1e-6
    || pass_k_max_abs_err >= 1e-12
    || kappa_abs_err >= 1e-12
    || pabak_abs_err >= 1e-12
    || krippendorff_nominal_abs_err >= 1e-12
    || krippendorff_ordinal_abs_err >= 1e-12
    || krippendorff_interval_abs_err >= 1e-12
    || psi_abs_err >= 1e-12
    || psi_minus_jeffreys_abs_err >= 1e-12
    || !cascade_audit.all_expected_tiers_matched
    || cascade_audit.cohens_kappa < 0.99
    || cascade_audit.cache_hits != 1
  {
    return Err("rie-eval v1.0.0 cross-language golden verification gate failed".into());
  }

  Ok(RieEvalV1VerificationReport {
    version: bundle.version,
    fixture_export_backend: bundle.export_backend,
    fixture_sha256: bundle.fixture_sha256,
    fixture_file_sha256,
    jev_dual_engine_parity,
    davidson_bt_theta_max_err,
    davidson_bt_elo_max_err,
    davidson_bt_nu_abs_err,
    pass_k_max_abs_err,
    kappa_abs_err,
    pabak_abs_err,
    krippendorff_nominal_abs_err,
    krippendorff_ordinal_abs_err,
    krippendorff_interval_abs_err,
    psi_abs_err,
    psi_minus_jeffreys_abs_err,
    cascade_audit,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[tokio::test]
  async fn test_end_to_end_golden_parity_sha256_and_no_proxy_cascade() -> BoxResult<()> {
    let fixture_path = resolve_default_fixture_path();
    let rep = run_full_verification(&fixture_path).await?;
    assert_eq!(rep.fixture_sha256, BUNDLED_FIXTURE_EMBEDDED_SHA256);
    assert_eq!(rep.fixture_file_sha256, BUNDLED_FIXTURE_FILE_SHA256);
    assert!(rep.jev_dual_engine_parity.candle_calibrated_prob_max_err < 1e-6);
    assert!(rep.jev_dual_engine_parity.burn_calibrated_prob_max_err < 1e-6);
    assert!(rep.jev_dual_engine_parity.candle_vs_burn_prob_max_err < 1e-6);
    assert!(rep.davidson_bt_theta_max_err < 1e-9);
    assert!(rep.pass_k_max_abs_err < 1e-12);
    assert!(rep.kappa_abs_err < 1e-12);
    assert!(rep.pabak_abs_err < 1e-12);
    assert!(rep.krippendorff_nominal_abs_err < 1e-12);
    assert!(rep.krippendorff_ordinal_abs_err < 1e-12);
    assert!(rep.krippendorff_interval_abs_err < 1e-12);
    assert!(rep.psi_abs_err < 1e-12);
    assert!(rep.psi_minus_jeffreys_abs_err < 1e-12);
    assert!(rep.cascade_audit.all_expected_tiers_matched);
    assert_eq!(rep.cascade_audit.cache_hits, 1);
    assert!(rep.cascade_audit.markdown_pr_report.contains("**PASS**"));
    Ok(())
  }
}
