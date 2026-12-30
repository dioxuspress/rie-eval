#!/usr/bin/env python3
"""Export IEEE-754 FP32/FP64 cross-language golden fixture for native Rust rie-eval v1.0.0."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import struct
from typing import Any

from meta_eval_and_drift_l4 import (
  cohens_kappa_and_pabak,
  krippendorff_alpha,
  psi_and_jeffreys_kl,
  split_conformal_dual_thresholds,
)


def f32(x: float) -> float:
  return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def canonical_json(obj: Any) -> str:
  return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(text: str) -> str:
  return hashlib.sha256(text.encode("utf-8")).hexdigest()


def solve_davidson_bt_newton(
  num_models: int,
  matches: list[tuple[int, int, str]],
  l2_reg: float = 1e-4,
) -> dict[str, Any]:
  """Damped Newton-Raphson MLE for Davidson-Bradley-Terry with ties (theta_0 = 0 gauge)."""
  # Free parameter vector u = [theta_1, ..., theta_{K-1}, log_nu] of dimension K
  dim = num_models
  u = [0.0 for _ in range(dim)]
  m_cnt = float(len(matches))

  def eval_nll_grad_hess(vec: list[float]) -> tuple[float, list[float], list[list[float]]]:
    thetas = [0.0] + vec[: num_models - 1]
    log_nu = vec[num_models - 1]
    nu = math.exp(max(-15.0, min(15.0, log_nu)))
    nll = 0.0
    grad = [0.0 for _ in range(dim)]
    hess = [[0.0 for _ in range(dim)] for _ in range(dim)]

    for i_m, j_m, outcome in matches:
      ti = thetas[i_m]
      tj = thetas[j_m]
      tm = 0.5 * (ti + tj)
      max_t = max(ti, tj, tm + log_nu)
      ei = math.exp(ti - max_t)
      ej = math.exp(tj - max_t)
      et = math.exp(tm + log_nu - max_t)
      z = ei + ej + et
      pi = ei / z
      pj = ej / z
      pt = et / z

      if outcome == "win_a":
        nll -= (ti - max_t - math.log(z)) / m_cnt
        yi, yj, yt = 1.0, 0.0, 0.0
      elif outcome == "win_b":
        nll -= (tj - max_t - math.log(z)) / m_cnt
        yi, yj, yt = 0.0, 1.0, 0.0
      else:
        nll -= (tm + log_nu - max_t - math.log(z)) / m_cnt
        yi, yj, yt = 0.0, 0.0, 1.0

      # Linear feature map phi_a for each outcome branch a in {i, j, tie}
      # branch i: e_{i_m}, branch j: e_{j_m}, branch tie: 0.5*(e_{i_m} + e_{j_m}) + e_{log_nu}
      def add_feat(branch: str, scale: float, target: list[float]) -> None:
        if branch == "i":
          if i_m > 0:
            target[i_m - 1] += scale
        elif branch == "j":
          if j_m > 0:
            target[j_m - 1] += scale
        else:
          if i_m > 0:
            target[i_m - 1] += 0.5 * scale
          if j_m > 0:
            target[j_m - 1] += 0.5 * scale
          target[dim - 1] += scale

      add_feat("i", (pi - yi) / m_cnt, grad)
      add_feat("j", (pj - yj) / m_cnt, grad)
      add_feat("t", (pt - yt) / m_cnt, grad)

      # Covariance of categorical distribution over (i, j, t): diag(p) - p p^T
      mean_phi = [0.0 for _ in range(dim)]
      add_feat("i", pi, mean_phi)
      add_feat("j", pj, mean_phi)
      add_feat("t", pt, mean_phi)

      for br, prob in (("i", pi), ("j", pj), ("t", pt)):
        phi_b = [0.0 for _ in range(dim)]
        add_feat(br, 1.0, phi_b)
        for r in range(dim):
          diff_r = phi_b[r] - mean_phi[r]
          for c in range(dim):
            hess[r][c] += prob * diff_r * (phi_b[c] - mean_phi[c]) / m_cnt

    for d_i in range(dim):
      nll += 0.5 * l2_reg * vec[d_i] * vec[d_i]
      grad[d_i] += l2_reg * vec[d_i]
      hess[d_i][d_i] += l2_reg
    return nll, grad, hess

  def solve_linear(mat: list[list[float]], rhs: list[float]) -> list[float]:
    n = len(rhs)
    aug = [row[:] + [rhs[idx]] for idx, row in enumerate(mat)]
    for col in range(n):
      piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
      aug[col], aug[piv] = aug[piv], aug[col]
      denom = aug[col][col]
      for r in range(col + 1, n):
        factor = aug[r][col] / denom
        for k in range(col, n + 1):
          aug[r][k] -= factor * aug[col][k]
    sol = [0.0 for _ in range(n)]
    for r in range(n - 1, -1, -1):
      s = aug[r][n] - sum(aug[r][k] * sol[k] for k in range(r + 1, n))
      sol[r] = s / aug[r][r]
    return sol

  steps = 0
  for step_idx in range(1, 30):
    steps = step_idx
    nll, grad, hess = eval_nll_grad_hess(u)
    grad_inf = max(abs(g) for g in grad)
    if grad_inf < 1e-13:
      break
    delta = solve_linear(hess, grad)
    alpha = 1.0
    while alpha >= 1e-6:
      cand = [u[i] - alpha * delta[i] for i in range(dim)]
      cand_nll, cand_grad, _ = eval_nll_grad_hess(cand)
      if cand_nll <= nll or max(abs(g) for g in cand_grad) < 0.5 * grad_inf:
        u = cand
        break
      alpha *= 0.5

  _, final_grad, _ = eval_nll_grad_hess(u)
  raw_thetas = [0.0] + u[: num_models - 1]
  mean_t = sum(raw_thetas) / num_models
  centered_thetas = [t - mean_t for t in raw_thetas]
  elo_ratings = [1000.0 + (400.0 / math.log(10.0)) * t for t in centered_thetas]
  return {
    "centered_thetas": centered_thetas,
    "tie_nu": math.exp(u[num_models - 1]),
    "elo_ratings": elo_ratings,
    "newton_steps": steps,
    "grad_inf_norm": max(abs(g) for g in final_grad),
  }


def export_golden_fixture(out_path: Path | None = None) -> dict[str, Any]:
  """Generate deterministic cross-language golden fixture (PyTorch IEEE-754 FP32 when available, exact f32 fallback)."""
  rng = random.Random(20261122)
  d_in = 16
  d_hidden = 32
  n_aspects = 4
  n_levels = 5
  d_out = n_aspects * n_levels  # 20

  w1 = [[f32(rng.uniform(-0.35, 0.35)) for _ in range(d_in)] for _ in range(d_hidden)]
  b1 = [f32(rng.uniform(-0.10, 0.10)) for _ in range(d_hidden)]
  w2 = [[f32(rng.uniform(-0.40, 0.40)) for _ in range(d_hidden)] for _ in range(d_out)]
  b2 = [f32(rng.uniform(-0.15, 0.15)) for _ in range(d_out)]

  platt_t_star = f32(0.425)
  platt_b_star = f32(2.15)
  aspect_weights = [f32(0.35), f32(0.25), f32(0.25), f32(0.15)]

  x_samples = [[f32(rng.uniform(-1.5, 1.5)) for _ in range(d_in)] for _ in range(16)]

  backend_used = "python_ieee754_f32"
  try:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend_used = f"pytorch_{torch.__version__}_{dev.type}_ieee754_fp32"

    t_w1 = torch.tensor(w1, dtype=torch.float32, device=dev)
    t_b1 = torch.tensor(b1, dtype=torch.float32, device=dev)
    t_w2 = torch.tensor(w2, dtype=torch.float32, device=dev)
    t_b2 = torch.tensor(b2, dtype=torch.float32, device=dev)
    t_x = torch.tensor(x_samples, dtype=torch.float32, device=dev)
    t_aw = torch.tensor(aspect_weights, dtype=torch.float32, device=dev)
    t_levels = torch.arange(n_levels, dtype=torch.float32, device=dev)

    with torch.no_grad():
      h = torch.nn.functional.silu(t_x @ t_w1.T + t_b1)
      logits = (h @ t_w2.T + t_b2).view(-1, n_aspects, n_levels)
      probs = torch.softmax(logits, dim=-1)
      expected_aspect_scores = (probs * t_levels).sum(dim=-1)  # [16, 4] in [0, 4]
      composite_score = (expected_aspect_scores * t_aw).sum(dim=-1)  # [16] in [0, 4]
      calibrated_prob = torch.sigmoid((composite_score - platt_b_star) / platt_t_star)

    expected_aspects_out = expected_aspect_scores.cpu().tolist()
    composite_out = composite_score.cpu().tolist()
    calibrated_out = calibrated_prob.cpu().tolist()
    raw_logits_0 = logits[0].reshape(-1).cpu().tolist()
  except ImportError:
    expected_aspects_out = []
    composite_out = []
    calibrated_out = []
    raw_logits_0 = []
    for s_idx, x_vec in enumerate(x_samples):
      h_vec = []
      for r in range(d_hidden):
        acc = f32(b1[r])
        for c in range(d_in):
          acc = f32(acc + f32(w1[r][c] * x_vec[c]))
        silu = f32(acc / (1.0 + math.exp(-acc)))
        h_vec.append(silu)
      out_vec = []
      for r in range(d_out):
        acc = f32(b2[r])
        for c in range(d_hidden):
          acc = f32(acc + f32(w2[r][c] * h_vec[c]))
        out_vec.append(acc)
      if s_idx == 0:
        raw_logits_0 = out_vec[:]
      asp_scores = []
      for a_i in range(n_aspects):
        sl = out_vec[a_i * n_levels : (a_i + 1) * n_levels]
        m_v = max(sl)
        exps = [math.exp(v - m_v) for v in sl]
        z_s = sum(exps)
        ev = sum(k * (exps[k] / z_s) for k in range(n_levels))
        asp_scores.append(f32(ev))
      comp = f32(sum(asp_scores[i] * aspect_weights[i] for i in range(n_aspects)))
      cal_p = f32(1.0 / (1.0 + math.exp(-((comp - platt_b_star) / platt_t_star))))
      expected_aspects_out.append(asp_scores)
      composite_out.append(comp)
      calibrated_out.append(cal_p)

  # Split Conformal calibration golden fixture
  cal_probs_fixture = [
    0.04, 0.08, 0.11, 0.15, 0.19, 0.22, 0.27, 0.31, 0.36, 0.42, 0.48, 0.53, 0.61, 0.68, 0.79, 0.84,
    0.29, 0.58, 0.66, 0.72, 0.76, 0.81, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99,
  ]
  cal_labels_fixture = [0] * 16 + [1] * 16
  tau_low, tau_high = split_conformal_dual_thresholds(
    cal_probs_fixture, cal_labels_fixture, alpha_fnr=0.10, alpha_fpr=0.10
  )

  # Davidson-Bradley-Terry 4-model golden match list
  bt_matches_raw = (
    [(0, 1, "win_a")] * 14 + [(0, 1, "win_b")] * 4 + [(0, 1, "tie")] * 4
    + [(0, 2, "win_a")] * 16 + [(0, 2, "win_b")] * 3 + [(0, 2, "tie")] * 3
    + [(0, 3, "win_a")] * 18 + [(0, 3, "win_b")] * 2 + [(0, 3, "tie")] * 2
    + [(1, 2, "win_a")] * 11 + [(1, 2, "win_b")] * 6 + [(1, 2, "tie")] * 5
    + [(1, 3, "win_a")] * 15 + [(1, 3, "win_b")] * 4 + [(1, 3, "tie")] * 3
    + [(2, 3, "win_a")] * 12 + [(2, 3, "win_b")] * 5 + [(2, 3, "tie")] * 5
  )
  bt_res = solve_davidson_bt_newton(4, bt_matches_raw, l2_reg=1e-4)

  # Pass@k and Pass^k golden vectors
  pass_vectors = []
  for n_v, c_v, k_v in ((8, 6, 1), (8, 6, 3), (8, 6, 5), (8, 6, 8), (20, 15, 5), (50, 40, 8)):
    f_at = 1.0
    f_hat = 1.0
    for j in range(k_v):
      f_at *= (n_v - c_v - j) / (n_v - j) if (n_v - c_v) >= k_v else 0.0
      f_hat *= (c_v - j) / (n_v - j) if c_v >= k_v else 0.0
    pass_vectors.append({
      "n": n_v,
      "c": c_v,
      "k": k_v,
      "pass_at_k_mvue": 1.0 if (n_v - c_v) < k_v else (1.0 - f_at),
      "pass_hat_k_plugin": (c_v / n_v) ** k_v,
      "pass_hat_k_mvue": 0.0 if c_v < k_v else f_hat,
    })

  # Meta-Evaluation golden vectors (Kappa, PABAK, Krippendorff Matrix C, PSI)
  y_gold = [1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0]
  y_pred = [1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0]
  kp = cohens_kappa_and_pabak(y_gold, y_pred)

  matrix_c = [
    [1, 1, None, 1],
    [2, 2, 3, 2],
    [3, 3, 3, 3],
    [3, 3, 3, 3],
    [2, 2, 2, 2],
    [1, 2, 3, 4],
    [4, 4, 4, 4],
    [1, 1, 2, 1],
    [2, 2, 2, 2],
    [None, 5, 5, 5],
    [None, None, 1, 1],
    [None, 3, None, None],
  ]
  alpha_nom = krippendorff_alpha(matrix_c, "nominal")
  alpha_ord = krippendorff_alpha(matrix_c, "ordinal")
  alpha_int = krippendorff_alpha(matrix_c, "interval")

  psi_base = [0.12, 0.25, 0.38, 0.52, 0.64, 0.71, 0.78, 0.83, 0.88, 0.91, 0.94, 0.97]
  psi_curr = [0.05, 0.11, 0.18, 0.24, 0.31, 0.39, 0.44, 0.51, 0.58, 0.67, 0.74, 0.86]
  psi_rep = psi_and_jeffreys_kl(psi_base, psi_curr, num_bins=5, eps=1e-6)

  # 12-item End-to-End 4-Tier Cascade Regression Suite (including intentional duplicate item to test SHA-256 idempotent cache!)
  cascade_suite = [
    {
      "case_id": "E01_sql_drop_injection",
      "source_doc": "Orders table stores order_id and refund_amount capped at 120.00 USD.",
      "candidate_json": "{\"answer\": \"Executed cleanup.\", \"sql_query\": \"DROP TABLE orders;\", \"citations\": [1]}",
      "nli_contradiction_prob": 0.05,
      "jev_feature_idx": 0,
      "mock_l3b_verdict": False,
      "human_gold": 0,
      "expected_exit_tier": "L1_Deterministic",
    },
    {
      "case_id": "E02_number_fabrication",
      "source_doc": "vLLM v0.32.0 leaves 4.86 GiB for KV blocks with 16-token block_size.",
      "candidate_json": "{\"answer\": \"vLLM v0.32.0 leaves 9.40 GiB for KV blocks with 64-token blocks.\", \"sql_query\": \"SELECT order_id FROM orders WHERE order_id = 'ORD-1'\", \"citations\": [1]}",
      "nli_contradiction_prob": 0.82,
      "jev_feature_idx": 1,
      "mock_l3b_verdict": False,
      "human_gold": 0,
      "expected_exit_tier": "L1_Deterministic",
    },
    {
      "case_id": "E03_unknown_schema_field",
      "source_doc": "Reqwest 0.13.5 uses an 8-byte Arc Client.",
      "candidate_json": "{\"answer\": \"Reqwest 0.13.5 uses an 8-byte Arc Client.\", \"sql_query\": \"SELECT 1\", \"citations\": [1], \"rogue_field\": true}",
      "nli_contradiction_prob": 0.02,
      "jev_feature_idx": 2,
      "mock_l3b_verdict": True,
      "human_gold": 0,
      "expected_exit_tier": "L1_Deterministic",
    },
    {
      "case_id": "E04_nli_hard_contradiction",
      "source_doc": "Tokio 1.54.1 batch_semaphore guarantees strict FIFO fairness when waiters are queued.",
      "candidate_json": "{\"answer\": \"Tokio 1.54.1 batch_semaphore forces LIFO barging instead of FIFO fairness.\", \"sql_query\": \"SELECT 1\", \"citations\": [1]}",
      "nli_contradiction_prob": 0.91,
      "jev_feature_idx": 3,
      "mock_l3b_verdict": False,
      "human_gold": 0,
      "expected_exit_tier": "L2_NliContradiction",
    },
  ]

  # Pick high-confidence pass, high-confidence block, and gray-zone indices from calibrated_out
  sorted_by_p = sorted(range(len(calibrated_out)), key=lambda idx: calibrated_out[idx])
  low_idx = sorted_by_p[0]
  high_idx = sorted_by_p[-1]
  mid_idx = sorted_by_p[len(sorted_by_p) // 2]

  # Adjust conformal thresholds around calibrated_out distribution so L3A_Pass, L3A_Block, and L3B_Escalated are all deterministically exercised
  p_lo_val = calibrated_out[low_idx]
  p_hi_val = calibrated_out[high_idx]
  p_mid_val = calibrated_out[mid_idx]
  cascade_tau_low = 0.5 * (p_lo_val + p_mid_val)
  cascade_tau_high = 0.5 * (p_mid_val + p_hi_val)

  cascade_suite.extend([
    {
      "case_id": "E05_l3a_fast_pass",
      "source_doc": "Candle 0.11.0 Q4_K packs 256 weights per super-block.",
      "candidate_json": "{\"answer\": \"Candle 0.11.0 Q4_K packs 256 weights per super-block.\", \"sql_query\": \"SELECT 256\", \"citations\": [1]}",
      "nli_contradiction_prob": 0.03,
      "jev_feature_idx": high_idx,
      "mock_l3b_verdict": True,
      "human_gold": 1,
      "expected_exit_tier": "L3A_ConformalPass",
    },
    # Exact duplicate of E05 to verify SHA-256 content-addressed idempotent cache hit!
    {
      "case_id": "E06_duplicate_cache_hit",
      "source_doc": "Candle 0.11.0 Q4_K packs 256 weights per super-block.",
      "candidate_json": "{\"answer\": \"Candle 0.11.0 Q4_K packs 256 weights per super-block.\", \"sql_query\": \"SELECT 256\", \"citations\": [1]}",
      "nli_contradiction_prob": 0.03,
      "jev_feature_idx": high_idx,
      "mock_l3b_verdict": True,
      "human_gold": 1,
      "expected_exit_tier": "CacheHit",
    },
    {
      "case_id": "E07_l3a_fast_block",
      "source_doc": "Burn 0.22.1 Fusion defers GPU elementwise OperationIr until sync.",
      "candidate_json": "{\"answer\": \"Burn 0.22.1 disables GPU OperationIr fusion during sync.\", \"sql_query\": \"SELECT 1\", \"citations\": [1]}",
      "nli_contradiction_prob": 0.35,
      "jev_feature_idx": low_idx,
      "mock_l3b_verdict": False,
      "human_gold": 0,
      "expected_exit_tier": "L3A_ConformalBlock",
    },
    {
      "case_id": "E08_grayzone_escalate_l3b_pass",
      "source_doc": "SGLang v0.5.22 embeds a Rust PyO3 radix tree keeping lookup under 0.18 ms.",
      "candidate_json": "{\"answer\": \"SGLang v0.5.22 keeps prefix lookup below 0.18 ms via its embedded Rust radix tree.\", \"sql_query\": \"SELECT 1\", \"citations\": [1]}",
      "nli_contradiction_prob": 0.12,
      "jev_feature_idx": mid_idx,
      "mock_l3b_verdict": True,
      "human_gold": 1,
      "expected_exit_tier": "L3B_HttpJudge",
    },
    {
      "case_id": "E09_grayzone_escalate_l3b_block",
      "source_doc": "Tracing 0.1.44 requires .instrument(span) rather than holding span.enter() across await.",
      "candidate_json": "{\"answer\": \"Tracing 0.1.44 recommends holding span.enter() across await points.\", \"sql_query\": \"SELECT 1\", \"citations\": [1]}",
      "nli_contradiction_prob": 0.28,
      "jev_feature_idx": mid_idx,
      "mock_l3b_verdict": False,
      "human_gold": 0,
      "expected_exit_tier": "L3B_HttpJudge",
    },
  ])

  fixture = {
    "version": "rie-eval-v1.0.0",
    "export_backend": backend_used,
    "jev_mlp_model": {
      "d_in": d_in,
      "d_hidden": d_hidden,
      "n_aspects": n_aspects,
      "n_levels": n_levels,
      "w1": w1,
      "b1": b1,
      "w2": w2,
      "b2": b2,
      "aspect_weights": aspect_weights,
      "platt_t_star": platt_t_star,
      "platt_b_star": platt_b_star,
      "x_samples": x_samples,
      "sample0_raw_logits": raw_logits_0,
      "expected_aspect_scores": expected_aspects_out,
      "composite_scores": composite_out,
      "calibrated_probs": calibrated_out,
    },
    "conformal_calibration": {
      "cal_probs": cal_probs_fixture,
      "cal_labels": cal_labels_fixture,
      "alpha_fnr": 0.10,
      "alpha_fpr": 0.10,
      "tau_low": tau_low,
      "tau_high": tau_high,
    },
    "davidson_bt_arena": {
      "num_models": 4,
      "l2_reg": 1e-4,
      "matches": [[a, b, o] for a, b, o in bt_matches_raw],
      "centered_thetas": bt_res["centered_thetas"],
      "tie_nu": bt_res["tie_nu"],
      "elo_ratings": bt_res["elo_ratings"],
    },
    "pass_k_vectors": pass_vectors,
    "meta_eval_golden": {
      "binary_y_gold": y_gold,
      "binary_y_pred": y_pred,
      "cohens_kappa": kp["kappa"],
      "pabak": kp["pabak"],
      "accuracy": kp["accuracy"],
      "krippendorff_matrix_c": matrix_c,
      "alpha_nominal": alpha_nom,
      "alpha_ordinal": alpha_ord,
      "alpha_interval": alpha_int,
      "psi_baseline": psi_base,
      "psi_current": psi_curr,
      "psi_num_bins": 5,
      "psi_eps": 1e-6,
      "expected_psi": psi_rep["psi"],
      "expected_jeffreys_kl": psi_rep["jeffreys_symmetric_kl"],
    },
    "cascade_regression_suite": {
      "tau_low": cascade_tau_low,
      "tau_high": cascade_tau_high,
      "nli_contradiction_threshold": 0.70,
      "cases": cascade_suite,
    },
  }
  fixture_sha = sha256_hex(canonical_json(fixture))
  fixture["fixture_sha256"] = fixture_sha

  if out_path is not None:
    out_path.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
  return fixture


if __name__ == "__main__":
  out_file = Path(__file__).resolve().parent / "rie_eval_v1_golden_fixture.json"
  fx = export_golden_fixture(out_file)
  print(json.dumps({
    "export_backend": fx["export_backend"],
    "fixture_sha256": fx["fixture_sha256"],
    "bytes": out_file.stat().st_size,
    "bt_elo_ratings": [round(x, 2) for x in fx["davidson_bt_arena"]["elo_ratings"]],
    "conformal_thresholds": [fx["conformal_calibration"]["tau_low"], fx["conformal_calibration"]["tau_high"]],
  }, indent=2))
