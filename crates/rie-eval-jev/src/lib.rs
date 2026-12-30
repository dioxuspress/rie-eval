//! Level 3A dual-engine native Rust `Candle 0.11.0` & `Burn 0.22.1 Flex` multi-aspect `Jev`
//! expected-value judge heads with Platt calibration and Mondrian split conformal parity checks.
//!
//! Isolates tensor/SIMD ML dependencies (`candle-core`, `candle-nn`, `burn`) from both the
//! zero-ML statistical kernel (`rie-eval-core`) and the async Tokio cascade runtime (`rie-eval`).

use std::fmt;
use std::time::Instant;

use burn::tensor::{
  Device as BurnDevice, Tensor as BurnTensor, TensorData, activation as burn_act,
};
use candle_core::{Device as CandleDevice, Module, Tensor as CandleTensor};
use candle_nn::{Linear as CandleLinear, ops as candle_ops};
use rie_eval_core::EvalError;
use rie_eval_core::stats::{ConformalFixture, calibrate_mondrian_conformal_thresholds};
use serde::{Deserialize, Serialize};

pub use rie_eval_core::stats::{ConformalRouteDecision, route_by_conformal_band};

#[derive(Debug)]
pub enum JevError {
  Core(EvalError),
  Candle(candle_core::Error),
  Shape(String),
  BurnData(String),
}

impl fmt::Display for JevError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Core(err) => write!(f, "core eval error: {err}"),
      Self::Candle(err) => write!(f, "candle tensor error: {err}"),
      Self::Shape(msg) => write!(f, "tensor shape mismatch: {msg}"),
      Self::BurnData(msg) => write!(f, "burn tensor data error: {msg}"),
    }
  }
}

impl std::error::Error for JevError {
  fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
    match self {
      Self::Core(err) => Some(err),
      Self::Candle(err) => Some(err),
      Self::Shape(_) | Self::BurnData(_) => None,
    }
  }
}

impl From<EvalError> for JevError {
  fn from(err: EvalError) -> Self {
    Self::Core(err)
  }
}

impl From<candle_core::Error> for JevError {
  fn from(err: candle_core::Error) -> Self {
    Self::Candle(err)
  }
}

pub type JevResult<T> = Result<T, JevError>;

#[derive(Debug, Clone, Deserialize)]
pub struct JevMlpFixture {
  pub d_in: usize,
  pub d_hidden: usize,
  pub n_aspects: usize,
  pub n_levels: usize,
  pub w1: Vec<Vec<f32>>,
  pub b1: Vec<f32>,
  pub w2: Vec<Vec<f32>>,
  pub b2: Vec<f32>,
  pub aspect_weights: Vec<f32>,
  pub platt_t_star: f32,
  pub platt_b_star: f32,
  pub x_samples: Vec<Vec<f32>>,
  pub sample0_raw_logits: Vec<f32>,
  pub expected_aspect_scores: Vec<Vec<f32>>,
  pub composite_scores: Vec<f32>,
  pub calibrated_probs: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct CandleJevBatchOutput {
  pub sample0_logits: Vec<f32>,
  pub aspect_scores: Vec<Vec<f32>>,
  pub composite_scores: Vec<f32>,
  pub calibrated_probs: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JevDualEngineParityReport {
  pub candle_raw_logits_max_err: f32,
  pub candle_aspect_scores_max_err: f32,
  pub candle_calibrated_prob_max_err: f32,
  pub burn_calibrated_prob_max_err: f32,
  pub candle_vs_burn_prob_max_err: f32,
  pub conformal_tau_low_err: f64,
  pub conformal_tau_high_err: f64,
  pub candle_batch_latency_us: f64,
  pub burn_batch_latency_us: f64,
}

fn flatten_2d(
  rows: &[Vec<f32>],
  expected_rows: usize,
  expected_cols: usize,
) -> JevResult<Vec<f32>> {
  if rows.len() != expected_rows {
    return Err(JevError::Shape(format!("expected {expected_rows} rows, got {}", rows.len())));
  }
  let mut flat = Vec::with_capacity(expected_rows * expected_cols);
  for r in rows {
    if r.len() != expected_cols {
      return Err(JevError::Shape(format!("expected {expected_cols} cols, got {}", r.len())));
    }
    flat.extend_from_slice(r);
  }
  Ok(flat)
}

fn transpose_rows_to_flat(rows: &[Vec<f32>], out_dim: usize, in_dim: usize) -> JevResult<Vec<f32>> {
  if rows.len() != out_dim {
    return Err(JevError::Shape(format!(
      "weight out_dim mismatch: expected {out_dim}, got {}",
      rows.len()
    )));
  }
  let mut t_flat = vec![0.0_f32; in_dim * out_dim];
  for (o_idx, r) in rows.iter().enumerate() {
    if r.len() != in_dim {
      return Err(JevError::Shape(format!(
        "weight in_dim mismatch: expected {in_dim}, got {}",
        r.len()
      )));
    }
    for (i_idx, &v) in r.iter().enumerate() {
      t_flat[i_idx * out_dim + o_idx] = v;
    }
  }
  Ok(t_flat)
}

/// Multi-aspect `Jev` expected-value + 2-parameter Platt judge head on `Candle 0.11.0`.
pub struct CandleMultiAspectJev {
  device: CandleDevice,
  fc1: CandleLinear,
  fc2: CandleLinear,
  n_aspects: usize,
  n_levels: usize,
  aspect_weights: CandleTensor,
  levels_grid: CandleTensor,
  platt_t_star: f64,
  platt_b_star: f64,
}

impl CandleMultiAspectJev {
  pub fn from_fixture(fx: &JevMlpFixture) -> JevResult<Self> {
    let device = CandleDevice::Cpu;
    let d_out = fx.n_aspects * fx.n_levels;
    let w1_flat = flatten_2d(&fx.w1, fx.d_hidden, fx.d_in)?;
    let w2_flat = flatten_2d(&fx.w2, d_out, fx.d_hidden)?;

    let w1_t = CandleTensor::from_vec(w1_flat, (fx.d_hidden, fx.d_in), &device)?;
    let b1_t = CandleTensor::from_vec(fx.b1.clone(), (fx.d_hidden,), &device)?;
    let w2_t = CandleTensor::from_vec(w2_flat, (d_out, fx.d_hidden), &device)?;
    let b2_t = CandleTensor::from_vec(fx.b2.clone(), (d_out,), &device)?;

    let aspect_weights =
      CandleTensor::from_vec(fx.aspect_weights.clone(), (1, fx.n_aspects), &device)?;
    let grid_vals: Vec<f32> = (0..fx.n_levels).map(|k| k as f32).collect();
    let levels_grid = CandleTensor::from_vec(grid_vals, (1, 1, fx.n_levels), &device)?;

    Ok(Self {
      device,
      fc1: CandleLinear::new(w1_t, Some(b1_t)),
      fc2: CandleLinear::new(w2_t, Some(b2_t)),
      n_aspects: fx.n_aspects,
      n_levels: fx.n_levels,
      aspect_weights,
      levels_grid,
      platt_t_star: f64::from(fx.platt_t_star),
      platt_b_star: f64::from(fx.platt_b_star),
    })
  }

  pub fn forward_batch(&self, x_rows: &[Vec<f32>], d_in: usize) -> JevResult<CandleJevBatchOutput> {
    let batch = x_rows.len();
    if batch == 0 {
      return Err(JevError::Shape("empty feature batch".to_string()));
    }
    let x_flat = flatten_2d(x_rows, batch, d_in)?;
    let x_t = CandleTensor::from_vec(x_flat, (batch, d_in), &self.device)?;
    let h_t = self.fc1.forward(&x_t)?.silu()?;
    let logits_flat = self.fc2.forward(&h_t)?;
    let sample0_logits = logits_flat.get(0)?.to_vec1::<f32>()?;

    let logits_3d = logits_flat.reshape((batch, self.n_aspects, self.n_levels))?;
    let probs = candle_ops::softmax_last_dim(&logits_3d)?;
    let aspect_ev = probs.broadcast_mul(&self.levels_grid)?.sum(2)?;
    let composite = aspect_ev.broadcast_mul(&self.aspect_weights)?.sum(1)?;
    let scaled = ((composite.clone() - self.platt_b_star)? / self.platt_t_star)?;
    let calibrated = candle_ops::sigmoid(&scaled)?;

    Ok(CandleJevBatchOutput {
      sample0_logits,
      aspect_scores: aspect_ev.to_vec2::<f32>()?,
      composite_scores: composite.to_vec1::<f32>()?,
      calibrated_probs: calibrated.to_vec1::<f32>()?,
    })
  }
}

/// Isomorphic multi-aspect `Jev` judge head on `Burn 0.22.1` (`Flex` CPU SIMD backend).
///
/// PyTorch linear weights use `[out, in]`; transposed once to `[in, out]` on load for Burn `x.matmul(w_t)`.
pub struct BurnMultiAspectJev {
  device: BurnDevice,
  d_in: usize,
  d_hidden: usize,
  n_aspects: usize,
  n_levels: usize,
  w1_t_flat: Vec<f32>,
  b1: Vec<f32>,
  w2_t_flat: Vec<f32>,
  b2: Vec<f32>,
  aspect_weights: Vec<f32>,
  platt_t_star: f32,
  platt_b_star: f32,
}

impl BurnMultiAspectJev {
  pub fn from_fixture(fx: &JevMlpFixture) -> JevResult<Self> {
    let d_out = fx.n_aspects * fx.n_levels;
    let w1_t_flat = transpose_rows_to_flat(&fx.w1, fx.d_hidden, fx.d_in)?;
    let w2_t_flat = transpose_rows_to_flat(&fx.w2, d_out, fx.d_hidden)?;
    Ok(Self {
      device: BurnDevice::flex(),
      d_in: fx.d_in,
      d_hidden: fx.d_hidden,
      n_aspects: fx.n_aspects,
      n_levels: fx.n_levels,
      w1_t_flat,
      b1: fx.b1.clone(),
      w2_t_flat,
      b2: fx.b2.clone(),
      aspect_weights: fx.aspect_weights.clone(),
      platt_t_star: fx.platt_t_star,
      platt_b_star: fx.platt_b_star,
    })
  }

  pub fn forward_calibrated_probs(&self, x_rows: &[Vec<f32>]) -> JevResult<Vec<f32>> {
    let batch = x_rows.len();
    if batch == 0 {
      return Err(JevError::Shape("empty feature batch".to_string()));
    }
    let d_out = self.n_aspects * self.n_levels;
    let x_flat = flatten_2d(x_rows, batch, self.d_in)?;

    let x_t = BurnTensor::<2>::from_data(TensorData::new(x_flat, [batch, self.d_in]), &self.device);
    let w1_t = BurnTensor::<2>::from_data(
      TensorData::new(self.w1_t_flat.clone(), [self.d_in, self.d_hidden]),
      &self.device,
    );
    let b1_t = BurnTensor::<2>::from_data(
      TensorData::new(self.b1.clone(), [1, self.d_hidden]),
      &self.device,
    );
    let h_t = burn_act::silu(x_t.matmul(w1_t) + b1_t);

    let w2_t = BurnTensor::<2>::from_data(
      TensorData::new(self.w2_t_flat.clone(), [self.d_hidden, d_out]),
      &self.device,
    );
    let b2_t =
      BurnTensor::<2>::from_data(TensorData::new(self.b2.clone(), [1, d_out]), &self.device);
    let logits_2d = h_t.matmul(w2_t) + b2_t;
    let logits_3d: BurnTensor<3> = logits_2d.reshape([batch, self.n_aspects, self.n_levels]);
    let probs_3d = burn_act::softmax(logits_3d, 2);

    let grid_vals: Vec<f32> = (0..self.n_levels).map(|k| k as f32).collect();
    let grid_t =
      BurnTensor::<3>::from_data(TensorData::new(grid_vals, [1, 1, self.n_levels]), &self.device);
    let aspect_ev_2d: BurnTensor<2> =
      (probs_3d * grid_t).sum_dim(2).reshape([batch, self.n_aspects]);
    let aw_t = BurnTensor::<2>::from_data(
      TensorData::new(self.aspect_weights.clone(), [1, self.n_aspects]),
      &self.device,
    );
    let comp_1d: BurnTensor<1> = (aspect_ev_2d * aw_t).sum_dim(1).reshape([batch]);
    let scaled = comp_1d.sub_scalar(self.platt_b_star).div_scalar(self.platt_t_star);
    let cal_probs = burn_act::sigmoid(scaled);

    cal_probs
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| JevError::BurnData(format!("Burn calibrated probs try_to_vec failed: {e:?}")))
  }
}

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> JevResult<f32> {
  if a.len() != b.len() {
    return Err(JevError::Shape(format!("f32 slice length mismatch: {} vs {}", a.len(), b.len())));
  }
  Ok(a.iter().zip(b.iter()).fold(0.0_f32, |acc, (&x, &y)| acc.max((x - y).abs())))
}

/// Run warmed-up dual-engine parity verification against a PyTorch IEEE-754 FP32 fixture.
pub fn verify_dual_engine_parity(
  jfx: &JevMlpFixture,
  conformal: &ConformalFixture,
) -> JevResult<(CandleMultiAspectJev, BurnMultiAspectJev, JevDualEngineParityReport)> {
  let candle_jev = CandleMultiAspectJev::from_fixture(jfx)?;
  let burn_jev = BurnMultiAspectJev::from_fixture(jfx)?;

  // Warmup pass on both engines before latency sampling
  let _ = candle_jev.forward_batch(&jfx.x_samples, jfx.d_in)?;
  let _ = burn_jev.forward_calibrated_probs(&jfx.x_samples)?;

  let t_c0 = Instant::now();
  let c_out = candle_jev.forward_batch(&jfx.x_samples, jfx.d_in)?;
  let candle_batch_latency_us = t_c0.elapsed().as_secs_f64() * 1e6;

  let t_b0 = Instant::now();
  let b_probs = burn_jev.forward_calibrated_probs(&jfx.x_samples)?;
  let burn_batch_latency_us = t_b0.elapsed().as_secs_f64() * 1e6;

  let candle_raw_logits_max_err = max_abs_diff_f32(&c_out.sample0_logits, &jfx.sample0_raw_logits)?;
  let mut candle_aspect_scores_max_err = 0.0_f32;
  for (got_row, exp_row) in c_out.aspect_scores.iter().zip(jfx.expected_aspect_scores.iter()) {
    candle_aspect_scores_max_err =
      candle_aspect_scores_max_err.max(max_abs_diff_f32(got_row, exp_row)?);
  }
  let candle_calibrated_prob_max_err =
    max_abs_diff_f32(&c_out.calibrated_probs, &jfx.calibrated_probs)?;
  let burn_calibrated_prob_max_err = max_abs_diff_f32(&b_probs, &jfx.calibrated_probs)?;
  let candle_vs_burn_prob_max_err = max_abs_diff_f32(&c_out.calibrated_probs, &b_probs)?;

  let (tau_low, tau_high) = calibrate_mondrian_conformal_thresholds(
    &conformal.cal_probs,
    &conformal.cal_labels,
    conformal.alpha_fnr,
    conformal.alpha_fpr,
  )?;

  let report = JevDualEngineParityReport {
    candle_raw_logits_max_err,
    candle_aspect_scores_max_err,
    candle_calibrated_prob_max_err,
    burn_calibrated_prob_max_err,
    candle_vs_burn_prob_max_err,
    conformal_tau_low_err: (tau_low - conformal.tau_low).abs(),
    conformal_tau_high_err: (tau_high - conformal.tau_high).abs(),
    candle_batch_latency_us,
    burn_batch_latency_us,
  };

  Ok((candle_jev, burn_jev, report))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_candle_and_burn_jev_exact_agreement_on_synthetic_head() -> JevResult<()> {
    let fx = JevMlpFixture {
      d_in: 2,
      d_hidden: 2,
      n_aspects: 2,
      n_levels: 3,
      w1: vec![vec![0.5, -0.3], vec![-0.2, 0.4]],
      b1: vec![0.1, -0.05],
      w2: vec![
        vec![0.2, -0.1],
        vec![0.3, 0.1],
        vec![-0.1, 0.4],
        vec![-0.2, 0.2],
        vec![0.1, 0.1],
        vec![0.4, -0.2],
      ],
      b2: vec![0.0; 6],
      aspect_weights: vec![0.6, 0.4],
      platt_t_star: 0.5,
      platt_b_star: 1.0,
      x_samples: vec![vec![1.0, -0.5], vec![-0.8, 0.9]],
      sample0_raw_logits: vec![0.0; 6],
      expected_aspect_scores: vec![vec![0.0; 2]; 2],
      composite_scores: vec![0.0; 2],
      calibrated_probs: vec![0.0; 2],
    };
    let candle = CandleMultiAspectJev::from_fixture(&fx)?;
    let burn = BurnMultiAspectJev::from_fixture(&fx)?;
    let c_out = candle.forward_batch(&fx.x_samples, fx.d_in)?;
    let b_out = burn.forward_calibrated_probs(&fx.x_samples)?;
    let diff = max_abs_diff_f32(&c_out.calibrated_probs, &b_out)?;
    assert!(diff < 1e-6, "Candle vs Burn mismatch: {diff}");
    Ok(())
  }
}
