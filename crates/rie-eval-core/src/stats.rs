//! Statistical power, debiasing, calibration, split conformal routing, Davidson-BT arena,
//! `Pass@k` / `Pass^k`, meta-evaluation agreement, and `PSI / Jeffreys KL` drift probes.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{EvalError, EvalResult};

// ---------------------------------------------------------------------------
// Ch01: Rogan-Gladen debiasing, PPI++, Wilson CI, McNemar, MDE, Stratified Bootstrap
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RoganGladenReport {
  pub raw_biased_rate: f64,
  pub debiased_theta: f64,
  pub youden_j: f64,
  pub std_error: f64,
  pub ci95_low: f64,
  pub ci95_high: f64,
  pub ci95_width: f64,
}

/// Rogan-Gladen debiased true pass-rate estimator with Delta-method propagated 95% CI.
pub fn rogan_gladen_debiased_rate(
  raw_pass_rate: f64,
  q1_tpr: f64,
  q0_tnr: f64,
  n_eval: usize,
  n_cal_pos: usize,
  n_cal_neg: usize,
  z_crit: f64,
) -> EvalResult<RoganGladenReport> {
  let youden_j = q1_tpr + q0_tnr - 1.0;
  if youden_j <= 1e-6 {
    return Err(EvalError::InvalidInput(
      "judge sensitivity + specificity must strictly exceed 1.0".to_string(),
    ));
  }
  let theta_hat = ((raw_pass_rate + q0_tnr - 1.0) / youden_j).clamp(0.0, 1.0);
  let var_eval = raw_pass_rate * (1.0 - raw_pass_rate) / (n_eval.max(1) as f64);
  let var_q1 = q1_tpr * (1.0 - q1_tpr) / (n_cal_pos.max(1) as f64);
  let var_q0 = q0_tnr * (1.0 - q0_tnr) / (n_cal_neg.max(1) as f64);
  let total_var =
    (var_eval + theta_hat * theta_hat * var_q1 + (1.0 - theta_hat) * (1.0 - theta_hat) * var_q0)
      / (youden_j * youden_j);
  let se = total_var.max(0.0).sqrt();
  let ci95_low = (theta_hat - z_crit * se).max(0.0);
  let ci95_high = (theta_hat + z_crit * se).min(1.0);
  Ok(RoganGladenReport {
    raw_biased_rate: raw_pass_rate,
    debiased_theta: theta_hat,
    youden_j,
    std_error: se,
    ci95_low,
    ci95_high,
    ci95_width: ci95_high - ci95_low,
  })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PpiEstimateReport {
  pub lambda_star: f64,
  pub ppi_mean: f64,
  pub ppi_se: f64,
  pub ppi_ci95_width: f64,
  pub human_only_mean: f64,
  pub human_only_se: f64,
  pub human_only_ci95_width: f64,
  pub naive_judge_mean: f64,
  pub naive_judge_ci95_width: f64,
  pub effective_sample_size_multiplier: f64,
}

fn slice_mean(xs: &[f64]) -> f64 {
  xs.iter().sum::<f64>() / (xs.len().max(1) as f64)
}

fn sample_var(xs: &[f64], mean: f64) -> f64 {
  if xs.len() <= 1 {
    return 0.0;
  }
  xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / ((xs.len() - 1) as f64)
}

/// Power-tuned Prediction-Powered Inference (`PPI++`, Angelopoulos et al., Science 2023).
pub fn ppi_power_tuned_estimate(
  y_gold: &[f64],
  f_labeled: &[f64],
  f_unlabeled: &[f64],
  z_crit: f64,
) -> EvalResult<PpiEstimateReport> {
  if y_gold.len() != f_labeled.len() || y_gold.len() < 2 || f_unlabeled.len() < 2 {
    return Err(EvalError::InvalidInput(
      "PPI++ requires matching labeled slices (>= 2) and unlabeled scores (>= 2)".to_string(),
    ));
  }
  let n = y_gold.len() as f64;
  let big_n = f_unlabeled.len() as f64;

  let my = slice_mean(y_gold);
  let mfl = slice_mean(f_labeled);
  let mfu = slice_mean(f_unlabeled);

  let cov_yf =
    y_gold.iter().zip(f_labeled.iter()).map(|(&y, &f)| (y - my) * (f - mfl)).sum::<f64>()
      / (n - 1.0);
  let var_fl = sample_var(f_labeled, mfl);
  let var_fu = sample_var(f_unlabeled, mfu);
  let var_f = 0.5 * (var_fl + var_fu);

  let denom = (1.0 + n / big_n) * var_f.max(1e-12);
  let lambda_star = (cov_yf / denom).clamp(0.0, 1.0);

  let rectifiers: Vec<f64> =
    y_gold.iter().zip(f_labeled.iter()).map(|(&y, &f)| y - lambda_star * f).collect();
  let mean_rect = slice_mean(&rectifiers);
  let var_rect = sample_var(&rectifiers, mean_rect);

  let ppi_mean = lambda_star * mfu + mean_rect;
  let ppi_se = ((lambda_star * lambda_star * var_fu / big_n) + (var_rect / n)).max(0.0).sqrt();

  let var_y = sample_var(y_gold, my);
  let human_only_se = (var_y / n).max(0.0).sqrt();
  let naive_se = (var_fu / big_n).max(0.0).sqrt();
  let ratio = human_only_se / ppi_se.max(1e-12);

  Ok(PpiEstimateReport {
    lambda_star,
    ppi_mean,
    ppi_se,
    ppi_ci95_width: 2.0 * z_crit * ppi_se,
    human_only_mean: my,
    human_only_se,
    human_only_ci95_width: 2.0 * z_crit * human_only_se,
    naive_judge_mean: mfu,
    naive_judge_ci95_width: 2.0 * z_crit * naive_se,
    effective_sample_size_multiplier: ratio * ratio,
  })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WilsonInterval {
  pub low: f64,
  pub high: f64,
  pub half_width: f64,
}

/// Wilson score binomial confidence interval (safe for small `n` and boundary pass rates).
pub fn wilson_confidence_interval(
  k_pass: usize,
  n_total: usize,
  z: f64,
) -> EvalResult<WilsonInterval> {
  if n_total == 0 || k_pass > n_total {
    return Err(EvalError::InvalidInput(format!(
      "invalid Wilson arguments: k={k_pass}, n={n_total}"
    )));
  }
  let n = n_total as f64;
  let p_hat = (k_pass as f64) / n;
  let z2 = z * z;
  let denom = 1.0 + z2 / n;
  let center = (p_hat + z2 / (2.0 * n)) / denom;
  let half = (z / denom) * ((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n))).sqrt();
  let low = (center - half).max(0.0);
  let high = (center + half).min(1.0);
  Ok(WilsonInterval { low, high, half_width: 0.5 * (high - low) })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct McNemarReport {
  pub n_total: usize,
  pub n00_both_fail: usize,
  pub n11_both_pass: usize,
  pub n10_only_a_pass: usize,
  pub n01_only_b_pass: usize,
  pub discordant_rate: f64,
  pub diff_b_minus_a: f64,
  pub mcnemar_exact_p_value: f64,
  pub mcnemar_chi2_cc: f64,
}

/// Overflow-safe exact two-sided binomial tail `2 * sum_{j=0}^{k} C(n, j) 0.5^n`.
fn exact_binomial_two_sided_half(n: usize, k_min: usize) -> f64 {
  if n == 0 {
    return 1.0;
  }
  // Log-space recurrence avoids factorial overflow for large discordant counts
  let mut log_fact = vec![0.0_f64; n + 1];
  for i in 1..=n {
    log_fact[i] = log_fact[i - 1] + (i as f64).ln();
  }
  let log_half = -(2.0_f64.ln());
  let mut terms = Vec::with_capacity(k_min + 1);
  let mut max_log = f64::NEG_INFINITY;
  for j in 0..=k_min {
    let lp = log_fact[n] - log_fact[j] - log_fact[n - j] + (n as f64) * log_half;
    if lp > max_log {
      max_log = lp;
    }
    terms.push(lp);
  }
  let sum_exp: f64 = terms.iter().map(|&lp| (lp - max_log).exp()).sum();
  (2.0 * (max_log + sum_exp.ln()).exp()).min(1.0)
}

/// Exact paired binomial McNemar test + continuity-corrected chi-squared statistic.
pub fn mcnemar_exact_and_chi2(scores_a: &[u8], scores_b: &[u8]) -> EvalResult<McNemarReport> {
  if scores_a.len() != scores_b.len() || scores_a.is_empty() {
    return Err(EvalError::InvalidInput("mismatched or empty McNemar score slices".to_string()));
  }
  let mut n00 = 0_usize;
  let mut n11 = 0_usize;
  let mut n10 = 0_usize;
  let mut n01 = 0_usize;
  for (&a, &b) in scores_a.iter().zip(scores_b.iter()) {
    match (a != 0, b != 0) {
      (false, false) => n00 += 1,
      (true, true) => n11 += 1,
      (true, false) => n10 += 1,
      (false, true) => n01 += 1,
    }
  }
  let n_disc = n10 + n01;
  let (p_exact, chi2_cc) = if n_disc == 0 {
    (1.0, 0.0)
  } else {
    let k_min = n10.min(n01);
    let diff_abs = n01.abs_diff(n10) as f64;
    let cc = (diff_abs - 1.0).max(0.0);
    (exact_binomial_two_sided_half(n_disc, k_min), (cc * cc) / (n_disc as f64))
  };
  let n_tot = scores_a.len() as f64;
  Ok(McNemarReport {
    n_total: scores_a.len(),
    n00_both_fail: n00,
    n11_both_pass: n11,
    n10_only_a_pass: n10,
    n01_only_b_pass: n01,
    discordant_rate: (n_disc as f64) / n_tot,
    diff_b_minus_a: ((n01 as f64) - (n10 as f64)) / n_tot,
    mcnemar_exact_p_value: p_exact,
    mcnemar_chi2_cc: chi2_cc,
  })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MdeSampleSizeReport {
  pub target_mde_pct: f64,
  pub n_required_independent_splits: usize,
  pub n_required_paired_same_golden_set: usize,
  pub sample_saving_ratio: f64,
}

/// Minimum Detectable Effect (`MDE`) sample size comparison: independent splits vs paired golden set.
pub fn paired_vs_independent_sample_size_mde(
  mde_delta: f64,
  baseline_acc: f64,
  discordant_rate: f64,
  z_alpha_2: f64,
  z_beta: f64,
) -> EvalResult<MdeSampleSizeReport> {
  if mde_delta <= 0.0 || mde_delta >= 1.0 || !(0.0..=1.0).contains(&baseline_acc) {
    return Err(EvalError::InvalidInput("invalid MDE delta or baseline accuracy".to_string()));
  }
  let p_a = baseline_acc;
  let p_b = (baseline_acc + mde_delta).min(0.999);
  let var_indep = p_a * (1.0 - p_a) + p_b * (1.0 - p_b);
  let var_paired = (discordant_rate - mde_delta * mde_delta).max(1e-6);
  let factor = ((z_alpha_2 + z_beta) / mde_delta).powi(2);
  let n_indep = (factor * var_indep).ceil() as usize;
  let n_paired = (factor * var_paired).ceil().max(1.0) as usize;
  Ok(MdeSampleSizeReport {
    target_mde_pct: mde_delta * 100.0,
    n_required_independent_splits: n_indep,
    n_required_paired_same_golden_set: n_paired,
    sample_saving_ratio: (n_indep as f64) / (n_paired as f64),
  })
}

/// Deterministic zero-dependency SplitMix64 PRNG for reproducible stratified bootstrap.
struct SplitMix64(u64);

impl SplitMix64 {
  fn new(seed: u64) -> Self {
    Self(seed)
  }

  fn next_u64(&mut self) -> u64 {
    self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = self.0;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
  }

  fn gen_index(&mut self, bound: usize) -> usize {
    (self.next_u64() as usize) % bound
  }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PairedBootstrapReport {
  pub observed_diff_b_minus_a: f64,
  pub paired_ci95_low: f64,
  pub paired_ci95_high: f64,
  pub paired_ci95_width: f64,
  pub paired_two_sided_p_value: f64,
  pub independent_ci95_low: f64,
  pub independent_ci95_high: f64,
  pub independent_ci95_width: f64,
  pub independent_two_sided_p_value: f64,
  pub variance_reduction_ratio: f64,
}

fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
  let n = sorted.len();
  if n == 0 {
    return 0.0;
  }
  let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
  let lo = pos.floor() as usize;
  let hi = pos.ceil() as usize;
  let frac = pos - (lo as f64);
  sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Stratified paired vs unpaired independent bootstrap eliminating stratum & item-difficulty variance.
pub fn paired_stratified_bootstrap(
  scores_a: &[f64],
  scores_b: &[f64],
  strata_ids: &[usize],
  n_boot: usize,
  seed: u64,
) -> EvalResult<PairedBootstrapReport> {
  if scores_a.len() != scores_b.len()
    || scores_a.len() != strata_ids.len()
    || scores_a.is_empty()
    || n_boot < 10
  {
    return Err(EvalError::InvalidInput("invalid stratified bootstrap inputs".to_string()));
  }
  let n_total = scores_a.len() as f64;
  let unique_strata: Vec<usize> =
    strata_ids.iter().copied().collect::<BTreeSet<_>>().into_iter().collect();
  let mut rng = SplitMix64::new(seed);

  let mut paired_a = vec![0.0_f64; n_boot];
  let mut paired_b = vec![0.0_f64; n_boot];
  let mut indep_a = vec![0.0_f64; n_boot];
  let mut indep_b = vec![0.0_f64; n_boot];

  for stratum in unique_strata {
    let idxs: Vec<usize> = strata_ids
      .iter()
      .enumerate()
      .filter_map(|(i, &s)| if s == stratum { Some(i) } else { None })
      .collect();
    let ns = idxs.len();
    let weight = (ns as f64) / n_total;
    for b_i in 0..n_boot {
      let mut sum_pa = 0.0;
      let mut sum_pb = 0.0;
      let mut sum_ia = 0.0;
      let mut sum_ib = 0.0;
      for _ in 0..ns {
        let j_shared = idxs[rng.gen_index(ns)];
        let j_a = idxs[rng.gen_index(ns)];
        let j_b = idxs[rng.gen_index(ns)];
        sum_pa += scores_a[j_shared];
        sum_pb += scores_b[j_shared];
        sum_ia += scores_a[j_a];
        sum_ib += scores_b[j_b];
      }
      paired_a[b_i] += weight * (sum_pa / (ns as f64));
      paired_b[b_i] += weight * (sum_pb / (ns as f64));
      indep_a[b_i] += weight * (sum_ia / (ns as f64));
      indep_b[b_i] += weight * (sum_ib / (ns as f64));
    }
  }

  let mut diff_p: Vec<f64> = paired_b.iter().zip(paired_a.iter()).map(|(b, a)| b - a).collect();
  let mut diff_i: Vec<f64> = indep_b.iter().zip(indep_a.iter()).map(|(b, a)| b - a).collect();
  let p_var = sample_var(&diff_p, slice_mean(&diff_p));
  let i_var = sample_var(&diff_i, slice_mean(&diff_i));

  let p_le = (diff_p.iter().filter(|&&d| d <= 0.0).count() as f64) / (n_boot as f64);
  let p_ge = (diff_p.iter().filter(|&&d| d >= 0.0).count() as f64) / (n_boot as f64);
  let i_le = (diff_i.iter().filter(|&&d| d <= 0.0).count() as f64) / (n_boot as f64);
  let i_ge = (diff_i.iter().filter(|&&d| d >= 0.0).count() as f64) / (n_boot as f64);

  diff_p.sort_by(f64::total_cmp);
  diff_i.sort_by(f64::total_cmp);
  let p_lo = sorted_quantile(&diff_p, 0.025);
  let p_hi = sorted_quantile(&diff_p, 0.975);
  let i_lo = sorted_quantile(&diff_i, 0.025);
  let i_hi = sorted_quantile(&diff_i, 0.975);

  Ok(PairedBootstrapReport {
    observed_diff_b_minus_a: slice_mean(scores_b) - slice_mean(scores_a),
    paired_ci95_low: p_lo,
    paired_ci95_high: p_hi,
    paired_ci95_width: p_hi - p_lo,
    paired_two_sided_p_value: (2.0 * p_le.min(p_ge)).min(1.0),
    independent_ci95_low: i_lo,
    independent_ci95_high: i_hi,
    independent_ci95_width: i_hi - i_lo,
    independent_two_sided_p_value: (2.0 * i_le.min(i_ge)).min(1.0),
    variance_reduction_ratio: i_var / p_var.max(1e-12),
  })
}

// ---------------------------------------------------------------------------
// Ch04 & Ch08: MAP Platt Calibration, ECE/Brier/AURC, Mondrian Split Conformal
// ---------------------------------------------------------------------------

pub fn sigmoid_f64(z: f64) -> f64 {
  if z >= 0.0 {
    let ez = (-z).exp();
    1.0 / (1.0 + ez)
  } else {
    let ez = z.exp();
    ez / (1.0 + ez)
  }
}

pub fn logit_f64(p: f64, eps: f64) -> f64 {
  let pc = p.clamp(eps, 1.0 - eps);
  (pc / (1.0 - pc)).ln()
}

/// Fitted 2-parameter Platt temperature/bias calibrator `p = sigmoid((z - b_star) / t_star)`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PlattCalibrator {
  pub t_star: f64,
  pub b_star: f64,
}

impl PlattCalibrator {
  pub fn predict_prob(&self, score: f64) -> f64 {
    let u = ((score - self.b_star) / self.t_star).clamp(-30.0, 30.0);
    sigmoid_f64(u)
  }
}

/// Fit MAP 2-parameter Newton-Raphson Platt calibrator (regularizing slope toward `0.50`
/// to prevent Hauck-Donner divergence under complete separation, matching Ch08).
pub fn fit_platt_map_newton(
  logits: &[f64],
  labels: &[u8],
  l2_slope_prior: f64,
  l2_bias_prior: f64,
) -> EvalResult<PlattCalibrator> {
  if logits.len() != labels.len() || logits.is_empty() {
    return Err(EvalError::InvalidInput("mismatched or empty Platt calibration data".to_string()));
  }
  let mut a = 0.50_f64;
  let mut c = 0.0_f64;
  let n = logits.len() as f64;

  for _ in 0..50 {
    let mut g_a = l2_slope_prior * (a - 0.50);
    let mut g_c = l2_bias_prior * c;
    let mut h_aa = l2_slope_prior;
    let mut h_ac = 0.0;
    let mut h_cc = l2_bias_prior;

    for (&z, &y_u8) in logits.iter().zip(labels.iter()) {
      let y = f64::from(u8::from(y_u8 != 0));
      let u = (a * z + c).clamp(-30.0, 30.0);
      let p = sigmoid_f64(u);
      let diff = p - y;
      let w = (p * (1.0 - p)).max(1e-8);
      g_a += diff * z / n;
      g_c += diff / n;
      h_aa += w * z * z / n;
      h_ac += w * z / n;
      h_cc += w / n;
    }
    let det = h_aa * h_cc - h_ac * h_ac;
    if det.abs() < 1e-14 {
      break;
    }
    let da = (h_cc * g_a - h_ac * g_c) / det;
    let dc = (-h_ac * g_a + h_aa * g_c) / det;
    a = (a - da).clamp(0.20, 3.0);
    c = (c - dc).clamp(-25.0, 25.0);
    if da.abs().max(dc.abs()) < 1e-9 {
      break;
    }
  }
  Ok(PlattCalibrator { t_star: 1.0 / a, b_star: -c / a })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CalibrationMetrics {
  pub ece: f64,
  pub brier: f64,
  pub nll: f64,
  pub aurc: f64,
}

/// Compute Expected Calibration Error (`ECE`), Brier score, NLL, and Selective Risk-Coverage `AURC`.
pub fn compute_calibration_metrics(
  probs: &[f64],
  labels: &[u8],
  n_bins: usize,
) -> EvalResult<CalibrationMetrics> {
  if probs.len() != labels.len() || probs.is_empty() || n_bins == 0 {
    return Err(EvalError::InvalidInput("invalid calibration metric inputs".to_string()));
  }
  let n = probs.len() as f64;
  let mut brier = 0.0;
  let mut nll = 0.0;
  for (&p, &y_u8) in probs.iter().zip(labels.iter()) {
    let y = f64::from(u8::from(y_u8 != 0));
    brier += (p - y) * (p - y);
    nll -= y * p.max(1e-12).ln() + (1.0 - y) * (1.0 - p).max(1e-12).ln();
  }
  brier /= n;
  nll /= n;

  let mut ece = 0.0;
  for b_idx in 0..n_bins {
    let lo = (b_idx as f64) / (n_bins as f64);
    let hi = ((b_idx + 1) as f64) / (n_bins as f64);
    let mut sum_p = 0.0;
    let mut sum_y = 0.0;
    let mut cnt = 0_usize;
    for (&p, &y_u8) in probs.iter().zip(labels.iter()) {
      let in_bin = (p >= lo && p < hi) || (b_idx + 1 == n_bins && p >= lo && p <= hi);
      if in_bin {
        sum_p += p;
        sum_y += f64::from(u8::from(y_u8 != 0));
        cnt += 1;
      }
    }
    if cnt > 0 {
      ece += ((cnt as f64) / n) * ((sum_p / (cnt as f64)) - (sum_y / (cnt as f64))).abs();
    }
  }

  let mut ranked: Vec<(f64, u8)> = probs.iter().copied().zip(labels.iter().copied()).collect();
  ranked.sort_by(|a, b| {
    let ca = a.0.max(1.0 - a.0);
    let cb = b.0.max(1.0 - b.0);
    cb.total_cmp(&ca)
  });
  let mut cum_err = 0_usize;
  let mut risk_sum = 0.0;
  for (k, (p, y)) in ranked.into_iter().enumerate() {
    let pred = u8::from(p >= 0.5);
    if pred != u8::from(y != 0) {
      cum_err += 1;
    }
    risk_sum += (cum_err as f64) / ((k + 1) as f64);
  }
  let aurc = risk_sum / n;

  Ok(CalibrationMetrics { ece, brier, nll, aurc })
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConformalFixture {
  pub cal_probs: Vec<f64>,
  pub cal_labels: Vec<u8>,
  pub alpha_fnr: f64,
  pub alpha_fpr: f64,
  pub tau_low: f64,
  pub tau_high: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConformalRouteDecision {
  FastPass,
  FastBlock,
  EscalateToL3B,
}

/// Mondrian class-conditional split conformal dual thresholds `(tau_low, tau_high)`.
pub fn calibrate_mondrian_conformal_thresholds(
  cal_probs: &[f64],
  cal_labels: &[u8],
  alpha_fnr: f64,
  alpha_fpr: f64,
) -> EvalResult<(f64, f64)> {
  if cal_probs.len() != cal_labels.len() || cal_probs.is_empty() {
    return Err(EvalError::InvalidInput(
      "mismatched or empty conformal calibration vectors".to_string(),
    ));
  }
  let mut neg_probs: Vec<f64> = cal_probs
    .iter()
    .zip(cal_labels.iter())
    .filter_map(|(&p, &y)| if y == 0 { Some(p) } else { None })
    .collect();
  let mut pos_probs: Vec<f64> = cal_probs
    .iter()
    .zip(cal_labels.iter())
    .filter_map(|(&p, &y)| if y == 1 { Some(p) } else { None })
    .collect();

  if neg_probs.is_empty() || pos_probs.is_empty() {
    return Err(EvalError::InvalidInput(
      "conformal calibration requires both positive and negative examples".to_string(),
    ));
  }
  neg_probs.sort_by(f64::total_cmp);
  pos_probs.sort_by(f64::total_cmp);

  let n0 = neg_probs.len();
  let n1 = pos_probs.len();
  let raw_high = (((n0 + 1) as f64) * (1.0 - alpha_fnr)).ceil() as isize - 1;
  let tau_high = if raw_high >= n0 as isize { 1.0 } else { neg_probs[raw_high.max(0) as usize] };

  let raw_low = (((n1 + 1) as f64) * alpha_fpr).floor() as isize - 1;
  let tau_low = if raw_low < 0 { 0.0 } else { pos_probs[(raw_low as usize).min(n1 - 1)] };

  if tau_low > tau_high {
    let mid = 0.5 * (tau_low + tau_high);
    Ok((mid - 0.05, mid + 0.05))
  } else {
    Ok((tau_low, tau_high))
  }
}

pub fn route_by_conformal_band(prob: f32, tau_low: f64, tau_high: f64) -> ConformalRouteDecision {
  let p = f64::from(prob);
  if p >= tau_high {
    ConformalRouteDecision::FastPass
  } else if p <= tau_low {
    ConformalRouteDecision::FastBlock
  } else {
    ConformalRouteDecision::EscalateToL3B
  }
}

// ---------------------------------------------------------------------------
// Ch05 & Ch07 & Ch08: Pass@k/Pass^k, Davidson-BT MLE, Kappa/PABAK/Alpha, PSI
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct PassKGoldenVector {
  pub n: usize,
  pub c: usize,
  pub k: usize,
  pub pass_at_k_mvue: f64,
  pub pass_hat_k_plugin: f64,
  pub pass_hat_k_mvue: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DavidsonBtFixture {
  pub num_models: usize,
  pub l2_reg: f64,
  pub matches: Vec<(usize, usize, String)>,
  pub centered_thetas: Vec<f64>,
  pub tie_nu: f64,
  pub elo_ratings: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MetaEvalGoldenFixture {
  pub binary_y_gold: Vec<u8>,
  pub binary_y_pred: Vec<u8>,
  pub cohens_kappa: f64,
  pub pabak: f64,
  pub accuracy: f64,
  pub krippendorff_matrix_c: Vec<Vec<Option<i32>>>,
  pub alpha_nominal: f64,
  pub alpha_ordinal: f64,
  #[serde(default)]
  pub alpha_interval: Option<f64>,
  pub psi_baseline: Vec<f64>,
  pub psi_current: Vec<f64>,
  pub psi_num_bins: usize,
  pub psi_eps: f64,
  pub expected_psi: f64,
  pub expected_jeffreys_kl: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlphaMetricLevel {
  Nominal,
  Ordinal,
  Interval,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DavidsonBtSolution {
  pub centered_thetas: Vec<f64>,
  pub tie_nu: f64,
  pub elo_ratings: Vec<f64>,
  pub newton_steps: usize,
  pub grad_inf_norm: f64,
}

/// Overflow-free hypergeometric MVUE `Pass@k = 1 - C(n - c, k) / C(n, k)`.
pub fn pass_at_k_mvue(n: usize, c: usize, k: usize) -> EvalResult<f64> {
  if n == 0 || c > n || k > n {
    return Err(EvalError::InvalidInput(format!("invalid Pass@k arguments: n={n}, c={c}, k={k}")));
  }
  if k == 0 {
    return Ok(0.0);
  }
  if n - c < k {
    return Ok(1.0);
  }
  let mut fail_prob = 1.0_f64;
  for j in 0..k {
    fail_prob *= ((n - c - j) as f64) / ((n - j) as f64);
  }
  Ok(1.0 - fail_prob)
}

/// Empirical plug-in `Pass^k = (c / n)^k` (convex upward-biased for small `n`).
pub fn pass_hat_k_plugin(n: usize, c: usize, k: usize) -> EvalResult<f64> {
  if n == 0 || c > n {
    return Err(EvalError::InvalidInput(format!("invalid Pass^k arguments: n={n}, c={c}, k={k}")));
  }
  let p = (c as f64) / (n as f64);
  Ok(p.powi(k as i32))
}

/// Finite-sample hypergeometric MVUE `Pass^k = C(c, k) / C(n, k)` eliminating Jensen optimistic bias.
pub fn pass_hat_k_mvue(n: usize, c: usize, k: usize) -> EvalResult<f64> {
  if n == 0 || c > n || k > n {
    return Err(EvalError::InvalidInput(format!(
      "invalid Pass^k MVUE arguments: n={n}, c={c}, k={k}"
    )));
  }
  if k == 0 {
    return Ok(1.0);
  }
  if c < k {
    return Ok(0.0);
  }
  let mut all_pass = 1.0_f64;
  for j in 0..k {
    all_pass *= ((c - j) as f64) / ((n - j) as f64);
  }
  Ok(all_pass)
}

fn solve_linear_partial_pivot(mat: &[Vec<f64>], rhs: &[f64]) -> EvalResult<Vec<f64>> {
  let n = rhs.len();
  if mat.len() != n {
    return Err(EvalError::Solver("Hessian matrix dimension mismatch".to_string()));
  }
  let mut aug: Vec<Vec<f64>> = Vec::with_capacity(n);
  for (r_idx, row) in mat.iter().enumerate() {
    if row.len() != n {
      return Err(EvalError::Solver("non-square Hessian row".to_string()));
    }
    let mut extended = Vec::with_capacity(n + 1);
    extended.extend_from_slice(row);
    extended.push(rhs[r_idx]);
    aug.push(extended);
  }

  for col in 0..n {
    let mut piv = col;
    let mut best_abs = aug[col][col].abs();
    for (r, row_ref) in aug.iter().enumerate().skip(col + 1) {
      let cand = row_ref[col].abs();
      if cand > best_abs {
        best_abs = cand;
        piv = r;
      }
    }
    if best_abs < 1e-15 {
      return Err(EvalError::Solver("singular Hessian in Davidson-BT solver".to_string()));
    }
    aug.swap(col, piv);
    let pivot_row = aug[col].clone();
    let denom = pivot_row[col];
    for row_mut in aug.iter_mut().skip(col + 1) {
      let factor = row_mut[col] / denom;
      for (cell, &piv_val) in row_mut.iter_mut().zip(pivot_row.iter()).skip(col) {
        *cell -= factor * piv_val;
      }
    }
  }

  let mut sol = vec![0.0_f64; n];
  for r in (0..n).rev() {
    let mut acc = aug[r][n];
    for c in (r + 1)..n {
      acc -= aug[r][c] * sol[c];
    }
    sol[r] = acc / aug[r][r];
  }
  Ok(sol)
}

/// Damped Newton-Raphson MLE solver for tie-aware `Davidson-Bradley-Terry` arena Elo ratings.
pub fn solve_davidson_bt_mle(
  num_models: usize,
  matches: &[(usize, usize, String)],
  l2_reg: f64,
) -> EvalResult<DavidsonBtSolution> {
  if num_models < 2 || matches.is_empty() {
    return Err(EvalError::InvalidInput(
      "Davidson-BT requires >= 2 models and non-empty match list".to_string(),
    ));
  }
  let dim = num_models;
  let mut u = vec![0.0_f64; dim];
  let m_cnt = matches.len() as f64;

  let eval_obj = |vec: &[f64]| -> EvalResult<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let mut thetas = Vec::with_capacity(num_models);
    thetas.push(0.0);
    thetas.extend_from_slice(&vec[..num_models - 1]);
    let log_nu = vec[num_models - 1].clamp(-15.0, 15.0);

    let mut nll = 0.0_f64;
    let mut grad = vec![0.0_f64; dim];
    let mut hess = vec![vec![0.0_f64; dim]; dim];

    for (i_m, j_m, outcome) in matches {
      if *i_m >= num_models || *j_m >= num_models {
        return Err(EvalError::InvalidInput("model index out of bounds in match list".to_string()));
      }
      let ti = thetas[*i_m];
      let tj = thetas[*j_m];
      let tm = 0.5 * (ti + tj);
      let max_t = ti.max(tj).max(tm + log_nu);
      let ei = (ti - max_t).exp();
      let ej = (tj - max_t).exp();
      let et = (tm + log_nu - max_t).exp();
      let z = ei + ej + et;
      let pi = ei / z;
      let pj = ej / z;
      let pt = et / z;

      let (yi, yj, yt) = match outcome.as_str() {
        "win_a" => {
          nll -= (ti - max_t - z.ln()) / m_cnt;
          (1.0, 0.0, 0.0)
        }
        "win_b" => {
          nll -= (tj - max_t - z.ln()) / m_cnt;
          (0.0, 1.0, 0.0)
        }
        "tie" => {
          nll -= (tm + log_nu - max_t - z.ln()) / m_cnt;
          (0.0, 0.0, 1.0)
        }
        other => {
          return Err(EvalError::InvalidInput(format!("unknown match outcome: {other}")));
        }
      };

      let add_feat = |branch: u8, scale: f64, target: &mut [f64]| match branch {
        0 => {
          if *i_m > 0 {
            target[*i_m - 1] += scale;
          }
        }
        1 => {
          if *j_m > 0 {
            target[*j_m - 1] += scale;
          }
        }
        _ => {
          if *i_m > 0 {
            target[*i_m - 1] += 0.5 * scale;
          }
          if *j_m > 0 {
            target[*j_m - 1] += 0.5 * scale;
          }
          target[dim - 1] += scale;
        }
      };

      add_feat(0, (pi - yi) / m_cnt, &mut grad);
      add_feat(1, (pj - yj) / m_cnt, &mut grad);
      add_feat(2, (pt - yt) / m_cnt, &mut grad);

      let mut mean_phi = vec![0.0_f64; dim];
      add_feat(0, pi, &mut mean_phi);
      add_feat(1, pj, &mut mean_phi);
      add_feat(2, pt, &mut mean_phi);

      for (br, prob) in [(0_u8, pi), (1_u8, pj), (2_u8, pt)] {
        let mut phi_b = vec![0.0_f64; dim];
        add_feat(br, 1.0, &mut phi_b);
        for r in 0..dim {
          let dr = phi_b[r] - mean_phi[r];
          for c in 0..dim {
            hess[r][c] += prob * dr * (phi_b[c] - mean_phi[c]) / m_cnt;
          }
        }
      }
    }

    for d_i in 0..dim {
      nll += 0.5 * l2_reg * vec[d_i] * vec[d_i];
      grad[d_i] += l2_reg * vec[d_i];
      hess[d_i][d_i] += l2_reg;
    }
    Ok((nll, grad, hess))
  };

  let mut steps = 0;
  for step_idx in 1..=30 {
    steps = step_idx;
    let (nll, grad, hess) = eval_obj(&u)?;
    let grad_inf = grad.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
    if grad_inf < 1e-13 {
      break;
    }
    let delta = solve_linear_partial_pivot(&hess, &grad)?;
    let mut step_alpha = 1.0_f64;
    while step_alpha >= 1e-6 {
      let cand: Vec<f64> =
        u.iter().zip(delta.iter()).map(|(&ui, &di)| ui - step_alpha * di).collect();
      let (cand_nll, cand_grad, _) = eval_obj(&cand)?;
      let cand_ginf = cand_grad.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
      if cand_nll <= nll || cand_ginf < 0.5 * grad_inf {
        u = cand;
        break;
      }
      step_alpha *= 0.5;
    }
  }

  let (_, final_grad, _) = eval_obj(&u)?;
  let grad_inf_norm = final_grad.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
  let mut raw_thetas = Vec::with_capacity(num_models);
  raw_thetas.push(0.0);
  raw_thetas.extend_from_slice(&u[..num_models - 1]);
  let mean_t = raw_thetas.iter().sum::<f64>() / (num_models as f64);
  let centered_thetas: Vec<f64> = raw_thetas.iter().map(|&t| t - mean_t).collect();
  let scale = 400.0 / 10.0_f64.ln();
  let elo_ratings: Vec<f64> = centered_thetas.iter().map(|&t| 1000.0 + scale * t).collect();

  Ok(DavidsonBtSolution {
    centered_thetas,
    tie_nu: u[num_models - 1].exp(),
    elo_ratings,
    newton_steps: steps,
    grad_inf_norm,
  })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BinaryAgreementMetrics {
  pub accuracy: f64,
  pub cohens_kappa: f64,
  pub pabak: f64,
  pub prevalence_index: f64,
  pub bias_index: f64,
}

/// Binary agreement suite: accuracy, `Cohen's kappa`, `PABAK`, Prevalence Index, and Bias Index.
pub fn cohens_kappa_and_pabak(y_gold: &[u8], y_pred: &[u8]) -> EvalResult<BinaryAgreementMetrics> {
  if y_gold.len() != y_pred.len() || y_gold.is_empty() {
    return Err(EvalError::InvalidInput("mismatched or empty binary agreement slices".to_string()));
  }
  let n = y_gold.len() as f64;
  let mut a = 0_usize;
  let mut b = 0_usize;
  let mut c = 0_usize;
  let mut d = 0_usize;
  for (&u, &v) in y_gold.iter().zip(y_pred.iter()) {
    match (u, v) {
      (1, 1) => a += 1,
      (1, 0) => b += 1,
      (0, 1) => c += 1,
      _ => d += 1,
    }
  }
  let p_o = ((a + d) as f64) / n;
  let p_a1 = ((a + b) as f64) / n;
  let p_b1 = ((a + c) as f64) / n;
  let p_e = p_a1 * p_b1 + (1.0 - p_a1) * (1.0 - p_b1);
  let cohens_kappa = if (1.0 - p_e).abs() < 1e-12 { 1.0 } else { (p_o - p_e) / (1.0 - p_e) };
  let pabak = 2.0 * p_o - 1.0;
  let prevalence_index = ((a as f64) - (d as f64)).abs() / n;
  let bias_index = ((b as f64) - (c as f64)).abs() / n;

  Ok(BinaryAgreementMetrics { accuracy: p_o, cohens_kappa, pabak, prevalence_index, bias_index })
}

/// Exact `Krippendorff's alpha` supporting 3+ raters, arbitrary `None` missing cells, and Nominal/Ordinal/Interval metrics.
pub fn krippendorff_alpha(
  ratings_by_unit: &[Vec<Option<i32>>],
  level: AlphaMetricLevel,
) -> EvalResult<f64> {
  let mut pairable_units: Vec<Vec<i32>> = Vec::new();
  let mut vocab = BTreeSet::new();
  for row in ratings_by_unit {
    let valid: Vec<i32> = row.iter().copied().flatten().collect();
    if valid.len() >= 2 {
      for &val in &valid {
        vocab.insert(val);
      }
      pairable_units.push(valid);
    }
  }
  if pairable_units.is_empty() {
    return Err(EvalError::InvalidInput("no pairable units with >= 2 annotations".to_string()));
  }
  let categories: Vec<i32> = vocab.into_iter().collect();
  let v_len = categories.len();
  if v_len <= 1 {
    return Ok(1.0);
  }

  let mut coincidence = vec![vec![0.0_f64; v_len]; v_len];
  for unit_vals in &pairable_units {
    let m_u = unit_vals.len();
    let mut counts = vec![0_usize; v_len];
    for &val in unit_vals {
      if let Ok(idx) = categories.binary_search(&val) {
        counts[idx] += 1;
      }
    }
    let denom = (m_u - 1) as f64;
    for c_i in 0..v_len {
      let n_uc = counts[c_i];
      if n_uc == 0 {
        continue;
      }
      for k_i in 0..v_len {
        let n_uk = counts[k_i];
        if c_i == k_i {
          coincidence[c_i][k_i] += ((n_uc * (n_uc - 1)) as f64) / denom;
        } else {
          coincidence[c_i][k_i] += ((n_uc * n_uk) as f64) / denom;
        }
      }
    }
  }

  let marginals: Vec<f64> = coincidence.iter().map(|r| r.iter().sum::<f64>()).collect();
  let total_n: f64 = marginals.iter().sum();
  if total_n <= 1.0 {
    return Ok(1.0);
  }

  let delta_sq = |c_i: usize, k_i: usize| -> f64 {
    if c_i == k_i {
      return 0.0;
    }
    match level {
      AlphaMetricLevel::Nominal => 1.0,
      AlphaMetricLevel::Interval => {
        let diff = (categories[c_i] as f64) - (categories[k_i] as f64);
        diff * diff
      }
      AlphaMetricLevel::Ordinal => {
        let (lo, hi) = if c_i < k_i { (c_i, k_i) } else { (k_i, c_i) };
        let sum_mid: f64 = marginals[lo..=hi].iter().sum();
        let rank_dist = sum_mid - 0.5 * (marginals[lo] + marginals[hi]);
        rank_dist * rank_dist
      }
    }
  };

  let mut d_obs = 0.0_f64;
  let mut d_exp = 0.0_f64;
  for c_i in 0..v_len {
    for k_i in (c_i + 1)..v_len {
      let d2 = delta_sq(c_i, k_i);
      d_obs += 2.0 * coincidence[c_i][k_i] * d2;
      d_exp += 2.0 * marginals[c_i] * marginals[k_i] * d2;
    }
  }
  d_exp /= total_n - 1.0;
  if d_exp <= 1e-15 {
    return Ok(1.0);
  }
  Ok(1.0 - (d_obs / d_exp))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DriftAlarmStatus {
  GreenStable,
  AmberCanaryAudit,
  RedDriftRecalibrateNow,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PsiDriftReport {
  pub psi: f64,
  pub kl_base_to_curr: f64,
  pub kl_curr_to_base: f64,
  pub jeffreys_symmetric_kl: f64,
  pub psi_minus_jeffreys_abs_err: f64,
  pub status: DriftAlarmStatus,
}

/// Population Stability Index (`PSI`) and exact symmetric `Jeffreys KL` drift probe.
pub fn psi_and_jeffreys_kl(
  baseline_scores: &[f64],
  current_scores: &[f64],
  num_bins: usize,
  eps: f64,
) -> EvalResult<PsiDriftReport> {
  if num_bins == 0 || baseline_scores.is_empty() || current_scores.is_empty() {
    return Err(EvalError::InvalidInput("invalid PSI inputs".to_string()));
  }
  let mut base_counts = vec![0_usize; num_bins];
  let mut curr_counts = vec![0_usize; num_bins];
  for &s in baseline_scores {
    let idx = ((s * (num_bins as f64)).floor() as isize).clamp(0, (num_bins - 1) as isize) as usize;
    base_counts[idx] += 1;
  }
  for &s in current_scores {
    let idx = ((s * (num_bins as f64)).floor() as isize).clamp(0, (num_bins - 1) as isize) as usize;
    curr_counts[idx] += 1;
  }

  let n_base = baseline_scores.len() as f64;
  let n_curr = current_scores.len() as f64;
  let mut p: Vec<f64> = base_counts.iter().map(|&c| (c as f64) / n_base + eps).collect();
  let mut q: Vec<f64> = curr_counts.iter().map(|&c| (c as f64) / n_curr + eps).collect();
  let sum_p: f64 = p.iter().sum();
  let sum_q: f64 = q.iter().sum();
  for x in &mut p {
    *x /= sum_p;
  }
  for x in &mut q {
    *x /= sum_q;
  }

  let mut psi = 0.0_f64;
  let mut kl_pq = 0.0_f64;
  let mut kl_qp = 0.0_f64;
  for (&p_b, &q_b) in p.iter().zip(q.iter()) {
    psi += (q_b - p_b) * (q_b / p_b).ln();
    kl_pq += p_b * (p_b / q_b).ln();
    kl_qp += q_b * (q_b / p_b).ln();
  }
  let jeffreys = kl_pq + kl_qp;
  let status = if psi >= 0.25 {
    DriftAlarmStatus::RedDriftRecalibrateNow
  } else if psi >= 0.10 {
    DriftAlarmStatus::AmberCanaryAudit
  } else {
    DriftAlarmStatus::GreenStable
  };

  Ok(PsiDriftReport {
    psi,
    kl_base_to_curr: kl_pq,
    kl_curr_to_base: kl_qp,
    jeffreys_symmetric_kl: jeffreys,
    psi_minus_jeffreys_abs_err: (psi - jeffreys).abs(),
    status,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_rogan_gladen_and_ppi_debiasing() -> EvalResult<()> {
    let true_theta = 0.28;
    let q1 = 0.91;
    let q0 = 0.76;
    let raw_p = true_theta * q1 + (1.0 - true_theta) * (1.0 - q0);
    let rg = rogan_gladen_debiased_rate(raw_p, q1, q0, 5000, 200, 200, 1.959_963_984_540_054)?;
    assert!((rg.debiased_theta - true_theta).abs() < 1e-12);

    // Biased judge (+0.15 upward shift) strongly correlated with y -> PPI++ removes bias & shrinks SE
    let y_gold: Vec<f64> = (0..80).map(|i| if i % 4 == 0 { 0.0 } else { 1.0 }).collect();
    let f_lab: Vec<f64> = y_gold.iter().map(|&y| (y * 0.8 + 0.18).min(1.0)).collect();
    let f_unlab: Vec<f64> = (0..2000).map(|i| if i % 4 == 0 { 0.18 } else { 0.98 }).collect();
    let ppi = ppi_power_tuned_estimate(&y_gold, &f_lab, &f_unlab, 1.959_963_984_540_054)?;
    assert!((ppi.ppi_mean - 0.75).abs() < 0.01);
    assert!(ppi.naive_judge_mean > 0.77);
    assert!(ppi.effective_sample_size_multiplier > 2.0);
    Ok(())
  }

  #[test]
  fn test_wilson_mcnemar_mde_and_stratified_bootstrap() -> EvalResult<()> {
    let w = wilson_confidence_interval(76, 100, 1.959_963_984_540_054)?;
    assert!(w.low > 0.66 && w.high < 0.84);

    // 4 strata x 25 items with positive item-difficulty correlation (15 both pass, 4 B-only, 1 A-only, 5 both fail)
    let mut a = Vec::with_capacity(100);
    let mut b = Vec::with_capacity(100);
    let mut strata = Vec::with_capacity(100);
    for s in 0..4 {
      for idx in 0..25 {
        let (va, vb) = if idx < 15 {
          (1_u8, 1_u8)
        } else if idx < 19 {
          (0_u8, 1_u8)
        } else if idx == 19 {
          (1_u8, 0_u8)
        } else {
          (0_u8, 0_u8)
        };
        a.push(va);
        b.push(vb);
        strata.push(s);
      }
    }
    let mc = mcnemar_exact_and_chi2(&a, &b)?;
    assert_eq!(mc.n10_only_a_pass, 4);
    assert_eq!(mc.n01_only_b_pass, 16);
    assert!(mc.mcnemar_exact_p_value < 0.012);

    let mde = paired_vs_independent_sample_size_mde(
      0.02,
      0.75,
      0.14,
      1.959_963_984_540_054,
      0.841_621_233_572_914_3,
    )?;
    assert!(mde.sample_saving_ratio > 2.5);

    let sa_f: Vec<f64> = a.iter().map(|&x| f64::from(x)).collect();
    let sb_f: Vec<f64> = b.iter().map(|&x| f64::from(x)).collect();
    let boot = paired_stratified_bootstrap(&sa_f, &sb_f, &strata, 1000, 20261121)?;
    assert!(boot.paired_ci95_low > 0.0);
    assert!(boot.variance_reduction_ratio > 1.5);
    Ok(())
  }

  #[test]
  fn test_platt_calibration_ece_aurc_and_krippendorff_canonical() -> EvalResult<()> {
    let logits = [-3.0, -2.0, -1.2, -0.5, 0.4, 1.1, 2.2, 3.5];
    let labels = [0_u8, 0, 0, 0, 1, 1, 1, 1];
    let cal = fit_platt_map_newton(&logits, &labels, 0.12, 1e-6)?;
    let probs: Vec<f64> = logits.iter().map(|&z| cal.predict_prob(z)).collect();
    let metrics = compute_calibration_metrics(&probs, &labels, 5)?;
    assert!(metrics.brier < 0.10 && metrics.aurc < 0.05);

    // Krippendorff (2011) canonical Matrix C with singleton unit 12
    let matrix_c = vec![
      vec![Some(1), Some(1), None, Some(1)],
      vec![Some(2), Some(2), Some(3), Some(2)],
      vec![Some(3), Some(3), Some(3), Some(3)],
      vec![Some(3), Some(3), Some(3), Some(3)],
      vec![Some(2), Some(2), Some(2), Some(2)],
      vec![Some(1), Some(2), Some(3), Some(4)],
      vec![Some(4), Some(4), Some(4), Some(4)],
      vec![Some(1), Some(1), Some(2), Some(1)],
      vec![Some(2), Some(2), Some(2), Some(2)],
      vec![None, Some(5), Some(5), Some(5)],
      vec![None, None, Some(1), Some(1)],
      vec![None, Some(3), None, None],
    ];
    assert!((krippendorff_alpha(&matrix_c, AlphaMetricLevel::Nominal)? - 0.743421).abs() < 1e-6);
    assert!((krippendorff_alpha(&matrix_c, AlphaMetricLevel::Ordinal)? - 0.815388).abs() < 1e-6);
    assert!((krippendorff_alpha(&matrix_c, AlphaMetricLevel::Interval)? - 0.849107).abs() < 1e-6);

    let psi = psi_and_jeffreys_kl(
      &[0.12, 0.25, 0.38, 0.52, 0.64, 0.71, 0.78, 0.83, 0.88, 0.91, 0.94, 0.97],
      &[0.05, 0.11, 0.18, 0.24, 0.31, 0.39, 0.44, 0.51, 0.58, 0.67, 0.74, 0.86],
      5,
      1e-6,
    )?;
    assert!(psi.psi_minus_jeffreys_abs_err < 1e-14);
    assert_eq!(psi.status, DriftAlarmStatus::RedDriftRecalibrateNow);
    Ok(())
  }
}
