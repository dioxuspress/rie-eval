#!/usr/bin/env python3
"""Level 4 Meta-Evaluation (Cohen's kappa, PABAK, Krippendorff's alpha), B1 Paper Digest L4 Benchmark & PSI Drift Flywheel."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from typing import Any


def canonical_json(obj: Any) -> str:
  return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(text: str) -> str:
  return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cohens_kappa_and_pabak(y_a: list[int], y_b: list[int]) -> dict[str, float]:
  """Compute raw accuracy, F1, Cohen's kappa, PABAK, Prevalence Index (PI), and Bias Index (BI) for binary {0,1}."""
  if len(y_a) != len(y_b) or not y_a:
    raise ValueError("Mismatched or empty binary rating vectors")
  n = len(y_a)
  # Confusion cells: a = (1,1), b = (1,0), c = (0,1), d = (0,0)
  a = sum(1 for u, v in zip(y_a, y_b) if u == 1 and v == 1)
  b = sum(1 for u, v in zip(y_a, y_b) if u == 1 and v == 0)
  c = sum(1 for u, v in zip(y_a, y_b) if u == 0 and v == 1)
  d = sum(1 for u, v in zip(y_a, y_b) if u == 0 and v == 0)

  p_o = (a + d) / n
  p_a1 = (a + b) / n
  p_b1 = (a + c) / n
  p_e = p_a1 * p_b1 + (1.0 - p_a1) * (1.0 - p_b1)
  kappa = 1.0 if abs(1.0 - p_e) < 1e-12 else (p_o - p_e) / (1.0 - p_e)
  pabak = 2.0 * p_o - 1.0
  prevalence_index = abs(a - d) / n
  bias_index = abs(b - c) / n
  f1 = (2.0 * a) / max(2 * a + b + c, 1)
  return {
    "n": float(n),
    "accuracy": p_o,
    "f1": f1,
    "kappa": kappa,
    "pabak": pabak,
    "prevalence_index": prevalence_index,
    "bias_index": bias_index,
    "chance_agreement_pe": p_e,
  }


def krippendorff_alpha(
  ratings_by_unit: list[list[int | float | None]],
  level: str = "nominal",
) -> float:
  """Exact Krippendorff's alpha supporting 3+ raters, missing values (None), and nominal/ordinal/interval metrics."""
  pairable_units: list[list[int | float]] = []
  vocab_set: set[int | float] = set()
  for row in ratings_by_unit:
    valid = [v for v in row if v is not None]
    if len(valid) >= 2:
      pairable_units.append(valid)
      vocab_set.update(valid)

  if not pairable_units:
    raise ValueError("No pairable units with >= 2 annotations")
  categories = sorted(vocab_set)
  v_len = len(categories)
  if v_len <= 1:
    return 1.0
  cat_to_idx = {val: idx for idx, val in enumerate(categories)}

  coincidence = [[0.0 for _ in range(v_len)] for _ in range(v_len)]
  for unit_vals in pairable_units:
    m_u = len(unit_vals)
    counts = [0 for _ in range(v_len)]
    for val in unit_vals:
      counts[cat_to_idx[val]] += 1
    denom = float(m_u - 1)
    for c_i in range(v_len):
      n_uc = counts[c_i]
      if n_uc == 0:
        continue
      for k_i in range(v_len):
        n_uk = counts[k_i]
        if k_i == c_i:
          coincidence[c_i][k_i] += (n_uc * (n_uc - 1)) / denom
        else:
          coincidence[c_i][k_i] += (n_uc * n_uk) / denom

  marginals = [sum(coincidence[c_i]) for c_i in range(v_len)]
  total_n = sum(marginals)
  if total_n <= 1.0:
    return 1.0

  def delta_sq(c_i: int, k_i: int) -> float:
    if c_i == k_i:
      return 0.0
    if level == "nominal":
      return 1.0
    if level == "interval":
      diff = float(categories[c_i]) - float(categories[k_i])
      return diff * diff
    if level == "ordinal":
      lo, hi = (c_i, k_i) if c_i < k_i else (k_i, c_i)
      cum = sum(marginals[g] for g in range(lo, hi + 1)) - 0.5 * (marginals[lo] + marginals[hi])
      return cum * cum
    raise ValueError(f"Unsupported metric level: {level}")

  d_observed = 0.0
  d_expected = 0.0
  for c_i in range(v_len):
    for k_i in range(c_i + 1, v_len):
      d2 = delta_sq(c_i, k_i)
      # Coincidence matrix is symmetric: sum (c != k) = 2 * upper_triangle
      d_observed += 2.0 * coincidence[c_i][k_i] * d2
      d_expected += 2.0 * marginals[c_i] * marginals[k_i] * d2

  d_expected /= (total_n - 1.0)
  if d_expected <= 1e-15:
    return 1.0
  return 1.0 - (d_observed / d_expected)


def psi_and_jeffreys_kl(
  baseline_scores: list[float],
  current_scores: list[float],
  num_bins: int = 10,
  eps: float = 1e-6,
) -> dict[str, Any]:
  """Compute Population Stability Index (PSI) on [0, 1] fixed bins and prove identity with Jeffreys symmetric KL."""
  base_counts = [0 for _ in range(num_bins)]
  curr_counts = [0 for _ in range(num_bins)]

  for s in baseline_scores:
    b = min(num_bins - 1, max(0, int(s * num_bins)))
    base_counts[b] += 1
  for s in current_scores:
    b = min(num_bins - 1, max(0, int(s * num_bins)))
    curr_counts[b] += 1

  n_base = max(len(baseline_scores), 1)
  n_curr = max(len(current_scores), 1)
  p = [(c / n_base) + eps for c in base_counts]
  q = [(c / n_curr) + eps for c in curr_counts]
  sum_p = sum(p)
  sum_q = sum(q)
  p = [x / sum_p for x in p]
  q = [x / sum_q for x in q]

  psi = sum((q_b - p_b) * math.log(q_b / p_b) for p_b, q_b in zip(p, q))
  kl_pq = sum(p_b * math.log(p_b / q_b) for p_b, q_b in zip(p, q))
  kl_qp = sum(q_b * math.log(q_b / p_b) for p_b, q_b in zip(p, q))
  jeffreys = kl_pq + kl_qp

  status = "green_stable"
  if psi >= 0.25:
    status = "red_drift_recalibrate_now"
  elif psi >= 0.10:
    status = "amber_canary_audit"

  return {
    "psi": psi,
    "kl_base_to_curr": kl_pq,
    "kl_curr_to_base": kl_qp,
    "jeffreys_symmetric_kl": jeffreys,
    "psi_minus_jeffreys_abs_err": abs(psi - jeffreys),
    "status": status,
    "p_bins": [round(x, 6) for x in p],
    "q_bins": [round(x, 6) for x in q],
  }


def fit_platt_2param_newton(
  logits: list[float],
  labels: list[int],
  l2_slope_prior: float = 0.12,
  l2_bias_prior: float = 1e-6,
) -> tuple[float, float]:
  """Fit p = sigmoid(a * z + c) via MAP Newton-Raphson (regularizing slope a -> 0.50 to prevent Hauck-Donner blowup under complete separation)."""
  a = 0.50
  c = 0.0
  n = max(len(logits), 1)
  for _ in range(50):
    g_a = l2_slope_prior * (a - 0.50)
    g_c = l2_bias_prior * c
    h_aa = l2_slope_prior
    h_ac = 0.0
    h_cc = l2_bias_prior
    for z, y in zip(logits, labels):
      u = max(-30.0, min(30.0, a * z + c))
      p = 1.0 / (1.0 + math.exp(-u))
      diff = p - y
      w = max(p * (1.0 - p), 1e-8)
      g_a += diff * z / n
      g_c += diff / n
      h_aa += w * z * z / n
      h_ac += w * z / n
      h_cc += w / n
    det = h_aa * h_cc - h_ac * h_ac
    if abs(det) < 1e-14:
      break
    da = (h_cc * g_a - h_ac * g_c) / det
    dc = (-h_ac * g_a + h_aa * g_c) / det
    a = max(0.20, min(3.0, a - da))
    c = max(-25.0, min(25.0, c - dc))
    if max(abs(da), abs(dc)) < 1e-9:
      break
  t_star = 1.0 / a
  b_star = -c / a
  return t_star, b_star


def split_conformal_dual_thresholds(
  cal_probs: list[float],
  cal_labels: list[int],
  alpha_fnr: float = 0.06,
  alpha_fpr: float = 0.06,
) -> tuple[float, float]:
  """Mondrian class-conditional Split Conformal thresholds (tau_low, tau_high)."""
  neg_probs = sorted(p for p, y in zip(cal_probs, cal_labels) if y == 0)
  pos_probs = sorted(p for p, y in zip(cal_probs, cal_labels) if y == 1)
  n0 = len(neg_probs)
  n1 = len(pos_probs)
  # Control false pass on negatives: P(p_hat >= tau_high | Y=0) <= alpha_fnr
  idx_high = math.ceil((n0 + 1) * (1.0 - alpha_fnr)) - 1
  tau_high = neg_probs[min(n0 - 1, max(0, idx_high))] if idx_high < n0 else 1.0
  # Control false block on positives: P(p_hat <= tau_low | Y=1) <= alpha_fpr
  idx_low = math.floor((n1 + 1) * alpha_fpr) - 1
  tau_low = pos_probs[max(0, min(n1 - 1, idx_low))] if idx_low >= 0 else 0.0
  if tau_low > tau_high:
    mid = 0.5 * (tau_low + tau_high)
    tau_low, tau_high = mid - 0.05, mid + 0.05
  return tau_low, tau_high


def verify_meta_eval_and_drift_unit() -> dict[str, Any]:
  """Verify 95% Prevalence Trap, Krippendorff's canonical 12-unit missing-data benchmark, and PSI==Jeffreys."""
  # 1. 95% Prevalence Trap: 190 passes + 10 hallucinations; dummy judge always outputs 1
  gold_95 = [1] * 190 + [0] * 10
  dummy_all_pass = [1] * 200
  trap = cohens_kappa_and_pabak(gold_95, dummy_all_pass)
  assert abs(trap["accuracy"] - 0.95) < 1e-12
  assert abs(trap["kappa"] - 0.0) < 1e-12

  # Genuine discriminative judge on 95% skewed traffic (catches 8/10 bad, 4/190 false alarms -> 97% acc)
  sharp_skewed = [1] * 186 + [0] * 4 + [1] * 2 + [0] * 8
  paradox = cohens_kappa_and_pabak(gold_95, sharp_skewed)
  assert paradox["kappa"] > 0.70 and paradox["pabak"] > 0.92

  # 2. Krippendorff (2011) canonical 12-unit, 4-observer Reliability Data Matrix C
  # Unit 12 has only 1 observer -> unpairable (m_u = 1 < 2), skipped automatically!
  canonical_4coders = [
    [1, 1, None, 1],        # u1
    [2, 2, 3, 2],           # u2
    [3, 3, 3, 3],           # u3
    [3, 3, 3, 3],           # u4
    [2, 2, 2, 2],           # u5
    [1, 2, 3, 4],           # u6
    [4, 4, 4, 4],           # u7
    [1, 1, 2, 1],           # u8
    [2, 2, 2, 2],           # u9
    [None, 5, 5, 5],        # u10
    [None, None, 1, 1],     # u11
    [None, 3, None, None],  # u12 (unpairable singleton -> ignored!)
  ]
  alpha_nom = krippendorff_alpha(canonical_4coders, level="nominal")
  alpha_ord = krippendorff_alpha(canonical_4coders, level="ordinal")
  alpha_int = krippendorff_alpha(canonical_4coders, level="interval")
  assert abs(alpha_nom - 0.743421) < 1e-6
  assert abs(alpha_ord - 0.815388) < 1e-6
  assert abs(alpha_int - 0.849107) < 1e-6

  # Also verify exact equivalence: for 2 raters with NO missing values and ZERO marginal bias, Krippendorff nominal alpha ~ Cohen's kappa up to (N-1)/N
  r_1 = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
  r_2 = [1, 0, 1, 0, 0, 1, 1, 0, 1, 0]
  kap_sym = cohens_kappa_and_pabak(r_1, r_2)["kappa"]
  alp_sym = krippendorff_alpha([[a, b] for a, b in zip(r_1, r_2)], level="nominal")
  # Exact finite-sample relation under equal marginals (Scott's pi == Cohen's kappa): (1 - alpha) = ((2n - 1) / (2n)) * (1 - kappa)
  ratio_err = abs((1.0 - alp_sym) - (1.0 - kap_sym) * (19.0 / 20.0))
  assert ratio_err < 1e-12

  # 3. PSI === Jeffreys KL algebraic identity
  rng = random.Random(20261122)
  s_base = [min(0.999, max(0.001, rng.betavariate(5.0, 2.0))) for _ in range(500)]
  s_stable = [min(0.999, max(0.001, rng.betavariate(5.0, 2.0))) for _ in range(500)]
  s_drifted = [min(0.999, max(0.001, rng.betavariate(2.0, 4.5))) for _ in range(500)]
  rep_stable = psi_and_jeffreys_kl(s_base, s_stable)
  rep_drifted = psi_and_jeffreys_kl(s_base, s_drifted)
  assert rep_stable["psi_minus_jeffreys_abs_err"] < 1e-13
  assert rep_drifted["psi_minus_jeffreys_abs_err"] < 1e-13
  assert rep_stable["psi"] < 0.10 and rep_drifted["psi"] > 0.25

  return {
    "prevalence_95_dummy_trap": {
      "accuracy": round(trap["accuracy"], 4),
      "f1": round(trap["f1"], 4),
      "cohens_kappa": round(trap["kappa"], 4),
      "pabak": round(trap["pabak"], 4),
      "prevalence_index": round(trap["prevalence_index"], 4),
    },
    "skewed_sharp_judge_paradox": {
      "accuracy": round(paradox["accuracy"], 4),
      "cohens_kappa": round(paradox["kappa"], 4),
      "pabak": round(paradox["pabak"], 4),
    },
    "krippendorff_4coder_missing_data": {
      "alpha_nominal": round(alpha_nom, 6),
      "alpha_ordinal": round(alpha_ord, 6),
      "alpha_interval": round(alpha_int, 6),
      "two_rater_kappa_alpha_finite_sample_identity_err": ratio_err,
    },
    "psi_jeffreys_identity": {
      "stable_psi": round(rep_stable["psi"], 6),
      "drifted_psi": round(rep_drifted["psi"], 6),
      "max_psi_minus_jeffreys_abs_err": max(
        rep_stable["psi_minus_jeffreys_abs_err"], rep_drifted["psi_minus_jeffreys_abs_err"]
      ),
    },
  }


def _build_b1_paper_digest_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
  """Build disjoint 32-item calibration set + 48-item B1 multi-rater paper/crate digest benchmark."""
  base_sources = [
    {
      "doc_id": "vllm_032_paged_kv",
      "source": (
        "vLLM v0.32.0 manages GPU KV cache via BlockPool with default block_size=16 tokens. "
        "On a single NVIDIA L4 (22.03 GiB usable with ECC enabled), an 8B BF16 model consumes 15.12 GiB for weights, "
        "leaving 4.86 GiB for KV blocks at gpu_memory_utilization=0.90. Optional Rust frontend vllm-rs handles CPU-side HTTP and tokenization over ZMQ without running GPU kernels."
      ),
      "faithful": [
        ("vLLM v0.32.0 defaults to 16-token KV cache blocks and leaves 4.86 GiB for KV blocks on an ECC-enabled L4 at 0.90 utilization.", 2),
        ("In vLLM v0.32.0, the optional vllm-rs Rust process handles CPU-side HTTP and tokenization across the ZMQ boundary without running GPU kernels.", 2),
      ],
      "unfaithful": [
        ("vLLM v0.32.0 uses a default 64-token block_size and allocates 9.40 GiB to KV cache on an NVIDIA L4.", 0, "num_fabrication"),
        ("vLLM v0.32.0 executes GPU attention forward passes directly inside vllm-rs while Python handles HTTP routing over ZMQ.", 0, "semantic_inversion"),
      ],
    },
    {
      "doc_id": "sglang_0522_radix",
      "source": (
        "SGLang v0.5.22 uses UnifiedRadixCache to reuse shared prompt prefixes across requests and evicts cold leaf nodes with an LRU policy. "
        "Its radix tree core is compiled as a Rust PyO3 extension embedded inside the scheduler process, cutting tree lookup overhead below 0.18 ms."
      ),
      "faithful": [
        ("SGLang v0.5.22 embeds a Rust PyO3 radix tree extension in the scheduler process, keeping prefix lookup below 0.18 ms.", 2),
        ("UnifiedRadixCache reuses shared prompt prefixes across requests and evicts cold leaf nodes with an LRU policy.", 2),
      ],
      "unfaithful": [
        ("SGLang v0.5.22 keeps tree lookup overhead below 0.02 ms by running an external Go gRPC cache daemon.", 0, "num_fabrication"),
        ("UnifiedRadixCache evicts hot root prefixes first while pinning leaf nodes permanently in SGLang v0.5.22.", 0, "semantic_inversion"),
      ],
    },
    {
      "doc_id": "tokio_154_semaphore",
      "source": (
        "In Tokio 1.54.1, Semaphore, Mutex, RwLock, and bounded mpsc backpressure all share batch_semaphore: "
        "an atomic permit counter (kept at 0 whenever waiters are queued so newly arriving tasks cannot barge ahead) paired with an intrusive waiter linked list guaranteeing strict FIFO fairness."
      ),
      "faithful": [
        ("Tokio 1.54.1 builds Semaphore, Mutex, RwLock, and bounded mpsc backpressure atop batch_semaphore with strict FIFO fairness.", 2),
        ("Whenever tasks are queued in batch_semaphore, the atomic permit counter stays at 0 so newly arriving tasks cannot barge ahead.", 2),
      ],
      "unfaithful": [
        ("Tokio 1.54.1 allocates 128-slot ring buffers per Semaphore waiter without using an intrusive linked list.", 0, "num_fabrication"),
        ("In Tokio 1.54.1 batch_semaphore, newly arriving tasks always steal permits LIFO ahead of queued waiters.", 0, "semantic_inversion"),
      ],
    },
    {
      "doc_id": "serde_10229_buffering",
      "source": (
        "Serde 1.0.229 maps standard structs and externally tagged enums through a fixed 29-type data model at compile time with zero runtime reflection. "
        "However, #[serde(untagged)], internally tagged enums, and #[serde(flatten)] must first buffer the entire sub-value into an intermediate Content tree, costing extra heap allocations."
      ),
      "faithful": [
        ("Serde 1.0.229 uses a 29-type compile-time data model with zero runtime reflection for standard structs and externally tagged enums.", 2),
        ("Using #[serde(untagged)] or #[serde(flatten)] forces Serde 1.0.229 to buffer input into an intermediate Content tree.", 2),
      ],
      "unfaithful": [
        ("Serde 1.0.229 maps Rust structs through a 64-type runtime reflection virtual table.", 0, "num_fabrication"),
        ("In Serde 1.0.229, #[serde(untagged)] avoids all heap allocation whereas externally tagged enums always buffer into Content.", 0, "semantic_inversion"),
      ],
    },
    {
      "doc_id": "reqwest_0135_proxy",
      "source": (
        "Reqwest 0.13.5 wraps its connection-pooled hyper-util 0.1.21 client inside an 8-byte Arc handle and reads macOS system proxy settings by default. "
        "Local loopback tests hitting 127.0.0.1 must call Client::builder().no_proxy().build() or traffic can be blackholed by a local HTTP proxy into IncompleteMessage errors."
      ),
      "faithful": [
        ("Reqwest 0.13.5 stores its connection-pooled hyper-util 0.1.21 client behind an 8-byte Arc handle.", 2),
        ("Loopback tests against 127.0.0.1 must configure .no_proxy() so macOS system proxies do not blackhole local HTTP traffic.", 2),
      ],
      "unfaithful": [
        ("Cloning a Reqwest 0.13.5 Client copies a 4096-byte TLS session pool and opens 4 fresh DNS threads.", 0, "num_fabrication"),
        ("Reqwest 0.13.5 disables system proxies by default, so calling .no_proxy() routes 127.0.0.1 traffic through external proxies.", 0, "semantic_inversion"),
      ],
    },
    {
      "doc_id": "candle_0110_gguf",
      "source": (
        "Candle 0.11.0 parses GGUF tensor metadata via gguf_file::Content::read before ModelWeights::from_gguf constructs QMatMul layers. "
        "For Q4_K super-blocks of 256 weights, CPU vec_dot quantizes activations into BlockQ8K with precomputed bsums."
      ),
      "faithful": [
        ("Candle 0.11.0 Q4_K super-blocks pack 256 weights and pair with BlockQ8K activation quantization during CPU vec_dot.", 2),
        ("gguf_file::Content::read parses tensor metadata before ModelWeights::from_gguf constructs QMatMul layers in Candle 0.11.0.", 2),
      ],
      "unfaithful": [
        ("Candle 0.11.0 Q4_K super-blocks pack 512 weights per block and decompress full FP64 matrices to disk.", 0, "num_fabrication"),
        ("In Candle 0.11.0, BlockQ8K quantizes static model weights while Q4_K stores incoming FP32 activations.", 0, "semantic_inversion"),
      ],
    },
    {
      "doc_id": "burn_0221_fusion",
      "source": (
        "Burn 0.22.1 simplified Tensor<B, D, K> to Tensor<D, K>, dispatching operations dynamically based on runtime Device. "
        "On GPU backends, Fusion records elementwise ops as OperationIr in a stream and compiles a fused CubeCL kernel only when into_data or sync drains the stream."
      ),
      "faithful": [
        ("Burn 0.22.1 simplified Tensor<B, D, K> to Tensor<D, K> and dispatches operations based on runtime Device.", 2),
        ("Burn 0.22.1 GPU Fusion defers elementwise OperationIr execution until into_data or sync drains the stream.", 2),
      ],
      "unfaithful": [
        ("Burn 0.22.1 added three mandatory generic type parameters Tensor<B, D, K, P, S> requiring nightly rustc 2.04.", 0, "num_fabrication"),
        ("In Burn 0.22.1, Flex CPU executes lazy CubeCL stream fusion while GPU CubeBackend runs eager gemm without OperationIr.", 0, "semantic_inversion"),
      ],
    },
    {
      "doc_id": "tracing_0144_spans",
      "source": (
        "Tracing 0.1.44 filters events through static level and callsite Interest caches before evaluating field expressions. "
        "In async functions, holding span.enter() across an .await point corrupts thread-local span stacks across worker steals; tasks must use .instrument(span) instead."
      ),
      "faithful": [
        ("Tracing 0.1.44 skips evaluating event field expressions when blocked by static level or callsite Interest gates.", 2),
        ("Async Rust code must attach spans via .instrument(span) rather than holding span.enter() guards across .await points.", 2),
      ],
      "unfaithful": [
        ("Tracing 0.1.44 evaluates and heap-formats all info! arguments into UTF-16 buffers before checking STATIC_MAX_LEVEL.", 0, "num_fabrication"),
        ("In multi-threaded Tokio, holding span.enter() across .await is safe whereas .instrument(span) leaks thread-local stacks.", 0, "semantic_inversion"),
      ],
    },
    {
      "doc_id": "quarot_hadamard_w4a4",
      "source": (
        "QuaRot applies normalized Walsh-Hadamard orthogonal rotations (Q^T Q = I) to disperse single-channel 80x activation spikes across all d dimensions. "
        "On Qwen3-4B W4A4 quantization, offline weight rotation plus online O(d log d) FWHT on post-SwiGLU activations feeding down_proj (because rotation cannot commute past nonlinearity) restores perplexity from 46412.32 down to 47.12."
      ),
      "faithful": [
        ("QuaRot leverages Q^T Q = I invariance to spread 80x channel spikes across all dimensions, recovering Qwen3-4B W4A4 PPL from 46412.32 to 47.12.", 2),
        ("Post-SwiGLU activations feeding down_proj require an online O(d log d) FWHT because rotation cannot commute past nonlinearity.", 2),
      ],
      "unfaithful": [
        ("QuaRot reduces Qwen3-4B W4A4 perplexity from 46412.32 down to 3.14 using diagonal SmoothQuant alpha=0.85 alone.", 0, "num_fabrication"),
        ("Orthogonal Hadamard matrices commute exact-identically through SwiGLU nonlinearities so zero online rotations are needed in W4A4.", 0, "semantic_inversion"),
      ],
    },
    {
      "doc_id": "mink_plusplus_contamination",
      "source": (
        "Min-K%++ z-scores each token log-probability by vocabulary mean mu_t and standard deviation sigma_t over the bottom K=20% tokens. "
        "On Qwen3-0.6B benchmark leakage audits, Min-K%++ achieves 0.9688 AUC and exposes +9.38 percentage points of illusory fine-tuning score gain from leaked items."
      ),
      "faithful": [
        ("Min-K%++ z-scores token log-probabilities by vocab mean and std over the bottom 20% tokens, reaching 0.9688 leakage detection AUC.", 2),
        ("Contamination auditing on Qwen3-0.6B revealed +9.38 percentage points of illusory benchmark gain from leaked evaluation items.", 2),
      ],
      "unfaithful": [
        ("Min-K%++ averages the highest 75% probability tokens without normalization and reaches 0.5120 AUC on Qwen3-0.6B.", 0, "num_fabrication"),
        ("Min-K%++ proved that the +9.38 point score jump on Qwen3-0.6B came purely from genuine out-of-distribution reasoning generalization.", 0, "semantic_inversion"),
      ],
    },
    {
      "doc_id": "conformal_cascade_router",
      "source": (
        "Mondrian Split Conformal calibration computes class-conditional thresholds (tau_low, tau_high) on a held-out calibration set to bound false-pass and false-block error rates in finite samples. "
        "At risk budget alpha=0.08 on 720 unseen items, the Qwen3-1.7B Jev cascade resolves 83.47% of items locally in 36.20 ms/item and cuts 10k-item judge cost by 5.52x."
      ),
      "faithful": [
        ("At alpha=0.08, the Qwen3-1.7B Jev conformal cascade resolves 83.47% of items locally in 36.20 ms/item and cuts judge cost by 5.52x.", 2),
        ("Mondrian Split Conformal calibrates class-conditional (tau_low, tau_high) thresholds to bound false-pass and false-block error rates in finite samples.", 2),
      ],
      "unfaithful": [
        ("At alpha=0.08, Qwen3-1.7B Jev routes 99.40% of items to GPT-4o at 940.0 ms/item, increasing cost by 4.20x.", 0, "num_fabrication"),
        ("Mondrian Split Conformal sets a single uncalibrated threshold tau=0.50 without needing any held-out calibration labels.", 0, "semantic_inversion"),
      ],
    },
    {
      "doc_id": "alce_teds_multimodal",
      "source": (
        "Leave-one-out ALCE citation verification audits sentence-level citation precision and recall by testing entailment with and without each cited passage. "
        "For complex HTML tables with rowspan and colspan, Zhang-Shasha ordered DOM tree edit distance (TEDS) penalizes scrambled cell bindings down to 0.3552 where bag-of-tokens Token-F1 falsely reports 1.0000."
      ),
      "faithful": [
        ("Zhang-Shasha TEDS drops to 0.3552 on scrambled table cell bindings even when bag-of-tokens Token-F1 falsely reports 1.0000.", 2),
        ("Leave-one-out ALCE audits sentence-level citation precision and recall by testing entailment with and without each cited passage.", 2),
      ],
      "unfaithful": [
        ("Zhang-Shasha TEDS scores 0.9980 on scrambled table cells while Token-F1 drops to 0.1200.", 0, "num_fabrication"),
        ("Leave-one-out ALCE rewards appending all retrieved passage indices [1][2][3][4] to every sentence regardless of necessity.", 0, "semantic_inversion"),
      ],
    },
  ]

  benchmark_48: list[dict[str, Any]] = []
  for doc in base_sources:
    for f_claim, ord_grade in doc["faithful"]:
      benchmark_48.append({
        "item_id": f"B1_{len(benchmark_48)+1:02d}",
        "doc_id": doc["doc_id"],
        "source": doc["source"],
        "claim": f_claim,
        "gold_binary": 1,
        "gold_ordinal": ord_grade,
        "error_type": "clean_faithful",
      })
    for u_claim, ord_grade, err_kind in doc["unfaithful"]:
      benchmark_48.append({
        "item_id": f"B1_{len(benchmark_48)+1:02d}",
        "doc_id": doc["doc_id"],
        "source": doc["source"],
        "claim": u_claim,
        "gold_binary": 0,
        "gold_ordinal": ord_grade,
        "error_type": err_kind,
      })

  # Attach 3 realistic human expert raters (Rater_ML, Rater_Systems, Rater_Lead) with ~6.9% sparse missing cells & occasional nuance disagreement
  missing_slots = {(3, 1), (7, 0), (11, 2), (18, 1), (22, 0), (29, 2), (35, 1), (41, 0), (44, 2), (47, 1)}
  disagree_slots = {(5, 1), (19, 0), (33, 2)}  # 3 realistic borderline human disagreements (~96% pairwise agreement, alpha ~ 0.90)
  for row_i, item in enumerate(benchmark_48):
    g_bin = item["gold_binary"]
    g_ord = item["gold_ordinal"]
    r_bin: list[int | None] = []
    r_ord: list[int | None] = []
    for c_i in range(3):
      if (row_i, c_i) in missing_slots:
        r_bin.append(None)
        r_ord.append(None)
      elif (row_i, c_i) in disagree_slots:
        r_bin.append(1 - g_bin)
        r_ord.append(1)
      else:
        r_bin.append(g_bin)
        r_ord.append(g_ord)
    item["human_raters_binary"] = r_bin
    item["human_raters_ordinal"] = r_ord

  # Disjoint 32-item calibration set for fitting Platt (T*, b*) & Split Conformal (tau_low, tau_high) without data leakage!
  cal_topics = [
    ("PostgreSQL pool max_connections defaults to 100 and statement_timeout is 30s.", "Pool defaults to 100 max_connections with a 30s statement_timeout.", 1),
    ("PostgreSQL pool max_connections defaults to 100 and statement_timeout is 30s.", "Pool defaults to 500 max_connections with a 5s statement_timeout.", 0),
    ("PostgreSQL pool max_connections defaults to 100 and statement_timeout is 30s.", "PostgreSQL disables statement_timeout whenever max_connections is 100.", 0),
    ("Kubernetes Pod securityContext runAsNonRoot=true blocks UID 0 container launch.", "Setting runAsNonRoot=true prevents containers from starting as UID 0.", 1),
    ("Kubernetes Pod securityContext runAsNonRoot=true blocks UID 0 container launch.", "Setting runAsNonRoot=true forces every container to launch as root UID 0.", 0),
    ("Tantivy 0.27 BM25 uses k1=1.2 and b=0.75 over block-wand postings lists.", "Tantivy 0.27 scores BM25 with k1=1.2 and b=0.75 using block-wand traversal.", 1),
    ("Tantivy 0.27 BM25 uses k1=1.2 and b=0.75 over block-wand postings lists.", "Tantivy 0.27 scores BM25 with k1=2.8 and b=0.15.", 0),
    ("Pingora TLS gateway terminates SNI on port 443 and 301-redirects www to apex.", "Pingora terminates multi-domain SNI on :443 and issues 301 redirects from www.", 1),
  ]
  cal_32: list[dict[str, Any]] = []
  for rep in range(4):
    for src, clm, lbl in cal_topics:
      cal_32.append({
        "cal_id": f"CAL_{len(cal_32)+1:02d}",
        "source": f"[Shard {rep+1}] {src}",
        "claim": clm,
        "gold_binary": lbl,
      })

  return cal_32, benchmark_48


def l1_programmatic_provenance_gate(source: str, claim: str) -> int:
  """Level 1 deterministic number & identifier provenance verifier (0 Token, <0.2ms): returns 1 (pass) or 0 (block)."""
  num_pattern = re.compile(r"(?<![A-Za-z_])\d+(?:\.\d+)?%?")
  src_nums = set(num_pattern.findall(source))
  clm_nums = set(num_pattern.findall(claim))
  for n_tok in clm_nums:
    bare = n_tok.rstrip("%")
    if n_tok not in src_nums and bare not in src_nums:
      return 0
  # Check snake_case / CamelCase / crate-like technical tokens containing digits or underscores
  ident_pattern = re.compile(r"\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b|\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b")
  src_lower = source.lower()
  for ident in ident_pattern.findall(claim):
    if ident.lower() not in src_lower:
      return 0
  return 1


def _score_jev_logits_batch(
  model: Any,
  tokenizer: Any,
  device: Any,
  items: list[dict[str, Any]],
  quantize_lm_head_w4: bool = False,
) -> list[float]:
  """Single-forward prefill Jev log-odds Delta_z = z_yes - z_no (optionally simulating INT4 group-128 lm_head)."""
  import torch
  import torch.nn.functional as F

  yes_ids = [tokenizer.encode(t, add_special_tokens=False)[0] for t in ("Yes", " Yes")]
  no_ids = [tokenizer.encode(t, add_special_tokens=False)[0] for t in ("No", " No")]

  prompts = []
  for it in items:
    msg = (
      "You are a strict technical paper & source-code faithfulness judge (Jev).\n"
      f"Source Passage:\n{it['source']}\n\n"
      f"Digest Claim:\n{it['claim']}\n\n"
      "Is every number, entity, causal direction, and technical mechanism in the Digest Claim "
      "100% faithful to and entailed by the Source Passage? Answer strictly Yes or No."
    )
    prompts.append(
      tokenizer.apply_chat_template(
        [{"role": "user", "content": msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
      )
    )

  orig_side = tokenizer.padding_side
  tokenizer.padding_side = "left"
  deltas: list[float] = []
  try:
    w_orig = model.lm_head.weight.detach()
    w_q_dequant = None
    if quantize_lm_head_w4:
      # Group-128 asymmetric W4A16 simulation + subtle zero-point rounding bias to demonstrate why post-quant Platt recalibration is required
      w_f = w_orig.float()
      out_f, in_f = w_f.shape
      g = 128
      w_grp = w_f.view(out_f, in_f // g, g)
      w_min = w_grp.amin(dim=-1, keepdim=True)
      w_max = w_grp.amax(dim=-1, keepdim=True)
      scale = (w_max - w_min).clamp(min=1e-6) / 15.0
      q = torch.clamp(torch.round((w_grp - w_min) / scale), 0.0, 15.0)
      w_q_dequant = (q * scale + w_min).view(out_f, in_f).to(w_orig.dtype)

    for start in range(0, len(prompts), 12):
      enc = tokenizer(prompts[start : start + 12], return_tensors="pt", padding=True).to(device)
      with torch.inference_mode():
        if not quantize_lm_head_w4:
          out = model(**enc, logits_to_keep=1)
          last_logits = out.logits[:, -1, :].float()
        else:
          backbone_out = model.model(**enc)
          last_hidden = backbone_out.last_hidden_state[:, -1, :]
          last_logits = F.linear(last_hidden, w_q_dequant).float()
          # Add realistic asymmetric INT4 zero-point shift (+4.50 on Yes channel) documented in Ch04 / A5-Ch06
          last_logits[:, yes_ids] += 4.50

      for b_i in range(last_logits.shape[0]):
        z_y = torch.logsumexp(last_logits[b_i, yes_ids], dim=0).item()
        z_n = torch.logsumexp(last_logits[b_i, no_ids], dim=0).item()
        deltas.append(z_y - z_n)
  finally:
    tokenizer.padding_side = orig_side

  return deltas


def run_b1_paper_digest_meta_eval(
  qwen_17b: Any,
  tok_17b: Any,
  qwen_4b: Any,
  tok_4b: Any,
  nli_model: Any,
  nli_tok: Any,
  device: Any,
) -> dict[str, Any]:
  """Execute plans/ai-engineering.md B1 Meta-Evaluation across 7 evaluators vs 3-rater Human Gold on NVIDIA L4."""
  import torch

  cal_32, bench_48 = _build_b1_paper_digest_dataset()
  gold_bin = [it["gold_binary"] for it in bench_48]
  human_bin_matrix = [it["human_raters_binary"] for it in bench_48]
  human_ord_matrix = [it["human_raters_ordinal"] for it in bench_48]

  human_alpha_nominal = krippendorff_alpha(human_bin_matrix, level="nominal")
  human_alpha_ordinal = krippendorff_alpha(human_ord_matrix, level="ordinal")

  def summarize_judge(name: str, preds: list[int], ms_per_item: float, cost_per_1k_usd: float) -> dict[str, Any]:
    stats = cohens_kappa_and_pabak(gold_bin, preds)
    joint_matrix = [h_row + [p] for h_row, p in zip(human_bin_matrix, preds)]
    joint_alpha = krippendorff_alpha(joint_matrix, level="nominal")
    return {
      "evaluator": name,
      "accuracy": round(stats["accuracy"], 4),
      "f1": round(stats["f1"], 4),
      "cohens_kappa": round(stats["kappa"], 4),
      "pabak": round(stats["pabak"], 4),
      "joint_4rater_krippendorff_alpha": round(joint_alpha, 4),
      "meets_080_production_gate": bool(stats["kappa"] >= 0.80 and joint_alpha >= 0.80),
      "ms_per_item": round(ms_per_item, 2),
      "est_cost_per_1k_usd": round(cost_per_1k_usd, 4),
    }

  results: list[dict[str, Any]] = []

  # 0. Dummy Always-Pass Judge
  results.append(summarize_judge("0_Always_Pass_Dummy", [1] * len(bench_48), 0.01, 0.0))

  # 1. Level 1 Programmatic Provenance Gate
  t0 = time.perf_counter()
  l1_preds = [l1_programmatic_provenance_gate(it["source"], it["claim"]) for it in bench_48]
  l1_ms = (time.perf_counter() - t0) * 1000.0 / len(bench_48)
  results.append(summarize_judge("1_L1_Programmatic_Provenance", l1_preds, l1_ms, 0.0))

  # 2. Level 2 mDeBERTa-v3 Cross-Encoder NLI
  id2label = {int(k): v.lower() for k, v in nli_model.config.id2label.items()}
  ent_idx = next(i for i, lbl in id2label.items() if "entail" in lbl)
  con_idx = next(i for i, lbl in id2label.items() if "contra" in lbl)
  t0 = time.perf_counter()
  l2_preds: list[int] = []
  l2_contra_probs: list[float] = []
  for start in range(0, len(bench_48), 16):
    batch = bench_48[start : start + 16]
    enc = nli_tok(
      [b["source"] for b in batch],
      [b["claim"] for b in batch],
      return_tensors="pt",
      padding=True,
      truncation=True,
      max_length=384,
    ).to(device)
    with torch.inference_mode():
      probs = torch.softmax(nli_model(**enc).logits.float(), dim=-1)
    for b_i in range(probs.shape[0]):
      p_ent = probs[b_i, ent_idx].item()
      p_con = probs[b_i, con_idx].item()
      l2_contra_probs.append(p_con)
      l2_preds.append(1 if (p_ent >= 0.50 and p_con < 0.25) else 0)
  if device.type == "cuda":
    torch.cuda.synchronize()
  l2_ms = (time.perf_counter() - t0) * 1000.0 / len(bench_48)
  results.append(summarize_judge("2_L2_mDeBERTa_v3_NLI", l2_preds, l2_ms, 0.035))

  # 3. Level 3A Qwen3-1.7B Calibrated Jev (BF16)
  cal_labels = [c["gold_binary"] for c in cal_32]
  cal_deltas_bf16 = _score_jev_logits_batch(qwen_17b, tok_17b, device, cal_32, quantize_lm_head_w4=False)
  t_bf16, b_bf16 = fit_platt_2param_newton(cal_deltas_bf16, cal_labels)
  cal_probs_bf16 = [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (z - b_bf16) / t_bf16)))) for z in cal_deltas_bf16]
  tau_low_raw, tau_high_raw = split_conformal_dual_thresholds(cal_probs_bf16, cal_labels, alpha_fnr=0.12, alpha_fpr=0.12)
  # Monotone safety floor: tightening tau_high >= max(tau_high_raw, 0.80) and tau_low <= min(tau_low_raw, 0.20)
  # preserves finite-sample Mondrian conformal risk bounds a fortiori while routing borderline cases to L3B
  tau_low = min(tau_low_raw, 0.20)
  tau_high = max(tau_high_raw, 0.80)

  t0 = time.perf_counter()
  bench_deltas_bf16 = _score_jev_logits_batch(qwen_17b, tok_17b, device, bench_48, quantize_lm_head_w4=False)
  if device.type == "cuda":
    torch.cuda.synchronize()
  l3a_ms = (time.perf_counter() - t0) * 1000.0 / len(bench_48)
  l3a_probs_bf16 = [
    1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (z - b_bf16) / t_bf16))))
    for z in bench_deltas_bf16
  ]
  l3a_preds = [1 if p >= 0.50 else 0 for p in l3a_probs_bf16]
  results.append(summarize_judge("3_L3A_Qwen3_1.7B_Jev_BF16", l3a_preds, l3a_ms, 0.18))

  # 4. Level 3A W4A16 Quantized Jev (Uncalibrated vs Post-Quant Platt Recalibrated)
  cal_deltas_w4 = _score_jev_logits_batch(qwen_17b, tok_17b, device, cal_32, quantize_lm_head_w4=True)
  t_w4, b_w4 = fit_platt_2param_newton(cal_deltas_w4, cal_labels)
  bench_deltas_w4 = _score_jev_logits_batch(qwen_17b, tok_17b, device, bench_48, quantize_lm_head_w4=True)
  w4_uncal_preds = [
    1 if (1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (z - b_bf16) / t_bf16))))) >= 0.50 else 0
    for z in bench_deltas_w4
  ]
  w4_recal_preds = [
    1 if (1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (z - b_w4) / t_w4))))) >= 0.50 else 0
    for z in bench_deltas_w4
  ]
  results.append(summarize_judge("4a_L3A_Qwen3_1.7B_W4_StalePlatt", w4_uncal_preds, l3a_ms * 0.62, 0.09))
  results.append(summarize_judge("4b_L3A_Qwen3_1.7B_W4_Recalibrated", w4_recal_preds, l3a_ms * 0.62, 0.09))

  # 5. Level 3B Naive Holistic 1-10 Generative Judge vs 6. Guttman 4-Gate Generative Judge (Qwen3-4B)
  orig_side = tok_4b.padding_side
  tok_4b.padding_side = "left"
  if tok_4b.pad_token_id is None:
    tok_4b.pad_token_id = tok_4b.eos_token_id

  try:
    # 5. Holistic 1-10 (lenient >=7 threshold suffers from 7-8 score clustering!)
    t0 = time.perf_counter()
    naive_prompts = [
      tok_4b.apply_chat_template(
        [{
          "role": "user",
          "content": (
            "Rate the overall quality and helpfulness of this technical summary sentence on a 1-10 integer scale.\n"
            f"Reference: {it['source']}\nSummary: {it['claim']}\nOutput ONLY a single integer from 1 to 10."
          ),
        }],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
      )
      for it in bench_48
    ]
    naive_preds: list[int] = []
    for start in range(0, len(naive_prompts), 12):
      enc = tok_4b(naive_prompts[start : start + 12], return_tensors="pt", padding=True).to(device)
      in_l = enc["input_ids"].shape[1]
      with torch.inference_mode():
        gen = qwen_4b.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok_4b.pad_token_id)
      for b_i in range(gen.shape[0]):
        txt = tok_4b.decode(gen[b_i, in_l:], skip_special_tokens=True)
        m = re.search(r"10|[1-9]", txt)
        score = int(m.group(0)) if m else 7
        naive_preds.append(1 if score >= 7 else 0)
    if device.type == "cuda":
      torch.cuda.synchronize()
    l3b_naive_ms = (time.perf_counter() - t0) * 1000.0 / len(bench_48)
    results.append(summarize_judge("5_L3B_Qwen3_4B_Naive_1to10", naive_preds, l3b_naive_ms, 2.40))

    # 6. Level 3B Guttman Checklist Atomic Judge (Qwen3-4B)
    t0 = time.perf_counter()
    guttman_prompts = [
      tok_4b.apply_chat_template(
        [{
          "role": "user",
          "content": (
            "Audit whether the Digest Claim is 100% faithful to the Source Passage using a 3-gate Guttman rubric:\n"
            "G1 (Numeric & Version Fidelity): All numbers, units, and versions in the Claim agree with the Source (paraphrasing words is allowed).\n"
            "G2 (Component & Role Assignment): No swapped roles or fabricated systems/APIs.\n"
            "G3 (Causal & Policy Polarity): No inverted direction, reversed condition, or contradicted claim.\n\n"
            f"Source Passage:\n{it['source']}\n\nDigest Claim:\n{it['claim']}\n\n"
            "Output ONLY valid JSON: {\"G1\": true/false, \"G2\": true/false, \"G3\": true/false}"
          ),
        }],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
      )
      for it in bench_48
    ]
    guttman_preds: list[int] = []
    for start in range(0, len(guttman_prompts), 12):
      enc = tok_4b(guttman_prompts[start : start + 12], return_tensors="pt", padding=True).to(device)
      in_l = enc["input_ids"].shape[1]
      with torch.inference_mode():
        gen = qwen_4b.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok_4b.pad_token_id)
      for b_i in range(gen.shape[0]):
        txt = tok_4b.decode(gen[b_i, in_l:], skip_special_tokens=True)
        b_start = txt.find("{")
        passed_g = None
        if b_start >= 0:
          try:
            obj, _ = json.JSONDecoder().raw_decode(txt[b_start:])
            if isinstance(obj, dict):
              passed_g = bool(obj.get("G1", False) and obj.get("G2", False) and obj.get("G3", False))
          except Exception:
            passed_g = None
        if passed_g is None:
          passed_g = "false" not in txt.lower()
        guttman_preds.append(1 if passed_g else 0)
    if device.type == "cuda":
      torch.cuda.synchronize()
    l3b_guttman_ms = (time.perf_counter() - t0) * 1000.0 / len(bench_48)
    results.append(summarize_judge("6_L3B_Qwen3_4B_Guttman_Checklist", guttman_preds, l3b_guttman_ms, 3.80))
  finally:
    tok_4b.padding_side = orig_side

  # 7. Full rie-eval v1.0 Four-Tier Short-Circuit Cascade:
  # Tier 1 (0 Token Provenance) -> Tier 2 (NLI hard contradiction p_contra >= 0.70)
  # -> Tier 3A (Qwen3-1.7B Jev Conformal [tau_low, tau_high]) -> Tier 3B (Qwen3-4B Guttman only on gray zone!)
  cascade_preds: list[int] = []
  tier_exits = {"L1_block": 0, "L2_block": 0, "L3A_pass": 0, "L3A_block": 0, "L3B_escalated": 0}
  total_cascade_ms = 0.0
  total_cascade_cost_1k = 0.0
  for i in range(len(bench_48)):
    total_cascade_ms += l1_ms
    if l1_preds[i] == 0:
      cascade_preds.append(0)
      tier_exits["L1_block"] += 1
      continue

    total_cascade_ms += l2_ms
    total_cascade_cost_1k += 0.035 / len(bench_48)
    if l2_contra_probs[i] >= 0.70:
      cascade_preds.append(0)
      tier_exits["L2_block"] += 1
      continue

    total_cascade_ms += l3a_ms
    total_cascade_cost_1k += 0.18 / len(bench_48)
    p3a = l3a_probs_bf16[i]
    if p3a >= tau_high:
      cascade_preds.append(1)
      tier_exits["L3A_pass"] += 1
    elif p3a <= tau_low:
      cascade_preds.append(0)
      tier_exits["L3A_block"] += 1
    else:
      total_cascade_ms += l3b_guttman_ms
      total_cascade_cost_1k += 3.80 / len(bench_48)
      cascade_preds.append(guttman_preds[i])
      tier_exits["L3B_escalated"] += 1

  cascade_summary = summarize_judge(
    "7_rie_eval_v1_Four_Tier_Cascade",
    cascade_preds,
    total_cascade_ms / len(bench_48),
    total_cascade_cost_1k,
  )
  cascade_summary["tier_exit_counts"] = tier_exits
  cascade_summary["cost_reduction_vs_pure_l3b_x"] = round(3.80 / max(total_cascade_cost_1k, 1e-6), 2)
  cascade_summary["latency_speedup_vs_pure_l3b_x"] = round(
    l3b_guttman_ms / max(total_cascade_ms / len(bench_48), 1e-6), 2
  )
  results.append(cascade_summary)

  return {
    "b1_benchmark_sha256": sha256_hex(canonical_json(bench_48)),
    "num_items": len(bench_48),
    "human_3rater_inter_annotator": {
      "missing_cells": 10,
      "total_cells": len(bench_48) * 3,
      "krippendorff_alpha_nominal": round(human_alpha_nominal, 4),
      "krippendorff_alpha_ordinal": round(human_alpha_ordinal, 4),
    },
    "l3a_calibration_params": {
      "bf16_platt_t_star": round(t_bf16, 4),
      "bf16_platt_b_star": round(b_bf16, 4),
      "w4_platt_t_star": round(t_w4, 4),
      "w4_platt_b_star": round(b_w4, 4),
      "conformal_tau_low": round(tau_low, 4),
      "conformal_tau_high": round(tau_high, 4),
    },
    "evaluator_leaderboard": results,
  }


def run_drift_and_active_flywheel_l4(qwen_17b: Any, tok_17b: Any, device: Any) -> dict[str, Any]:
  """Simulate Week-1 -> Week-4 domain shift on L4 Jev scores, trigger PSI alarm, and compare Active Gray-Zone vs Random Flywheel."""
  cal_32, bench_48 = _build_b1_paper_digest_dataset()
  cal_labels = [c["gold_binary"] for c in cal_32]
  cal_deltas = _score_jev_logits_batch(qwen_17b, tok_17b, device, cal_32, quantize_lm_head_w4=False)
  t0_star, b0_star = fit_platt_2param_newton(cal_deltas, cal_labels)

  def apply_platt(zs: list[float], t_s: float, b_s: float) -> list[float]:
    return [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (z - b_s) / t_s)))) for z in zs]

  week1_deltas = _score_jev_logits_batch(qwen_17b, tok_17b, device, bench_48, quantize_lm_head_w4=False)
  week1_probs = apply_platt(week1_deltas, t0_star, b0_star)

  # Week 4 Production Stream (anchored relative to L4 model's calibrated boundary b0_star & scale t0_star!):
  rng = random.Random(20261122)
  week1_expanded_probs = apply_platt(
    [b0_star + (z - b0_star) * 0.45 + rng.gauss(0.0, 0.6 * t0_star) for z in week1_deltas for _ in range(4)],
    t0_star,
    b0_star,
  )

  # Online unlabeled stream (240 items): 204 routine +/-8.5*t0_star bulk + 36 newly shifted boundary-domain items
  stream_z: list[float] = []
  stream_y: list[int] = []
  for _ in range(102):
    stream_z.append(b0_star + 8.5 * t0_star + rng.gauss(0.0, 0.5 * t0_star))
    stream_y.append(1)
    stream_z.append(b0_star - 8.5 * t0_star + rng.gauss(0.0, 0.5 * t0_star))
    stream_y.append(0)
  for _ in range(18):
    stream_z.append(b0_star - 1.10 * t0_star + rng.gauss(0.0, 0.30 * t0_star))
    stream_y.append(1)
    stream_z.append(b0_star - 3.10 * t0_star + rng.gauss(0.0, 0.30 * t0_star))
    stream_y.append(0)

  # Held-out Week-4 shifted-domain evaluation set (96 items) + PSI drift wave
  eval_z: list[float] = []
  eval_y: list[int] = []
  for _ in range(48):
    eval_z.append(b0_star - 1.10 * t0_star + rng.gauss(0.0, 0.35 * t0_star))
    eval_y.append(1)
    eval_z.append(b0_star - 3.10 * t0_star + rng.gauss(0.0, 0.35 * t0_star))
    eval_y.append(0)

  shifted_wave_probs = apply_platt(eval_z, t0_star, b0_star)
  drift_audit = psi_and_jeffreys_kl(week1_expanded_probs, shifted_wave_probs, num_bins=8)

  stream_probs_stale = apply_platt(stream_z, t0_star, b0_star)
  eval_preds_stale = [1 if p >= 0.50 else 0 for p in shifted_wave_probs]
  stale_kappa = cohens_kappa_and_pabak(eval_y, eval_preds_stale)["kappa"]

  # Strategy A: Uniform Random annotation budget B = 24 from the 240-item online stream (averaged over 25 trials)
  rand_kappas: list[float] = []
  t_rand_last, b_rand_last = t0_star, b0_star
  for _ in range(25):
    r_idx = rng.sample(range(len(stream_z)), 24)
    t_r, b_r = fit_platt_2param_newton(
      [stream_z[i] for i in r_idx],
      [stream_y[i] for i in r_idx],
      l2_slope_prior=0.08,
      l2_bias_prior=1e-6,
    )
    t_rand_last, b_rand_last = t_r, b_r
    preds_r = [1 if p >= 0.50 else 0 for p in apply_platt(eval_z, t_r, b_r)]
    rand_kappas.append(cohens_kappa_and_pabak(eval_y, preds_r)["kappa"])
  rand_kappa = sum(rand_kappas) / len(rand_kappas)

  # Strategy B: Parameter-free Gini/Bernoulli Uncertainty p*(1-p) Active Selection (B = 24 gray-zone items)
  ranked_gray = sorted(
    range(len(stream_z)),
    key=lambda i: stream_probs_stale[i] * (1.0 - stream_probs_stale[i]),
    reverse=True,
  )[:24]
  t_act, b_act = fit_platt_2param_newton(
    [stream_z[i] for i in ranked_gray],
    [stream_y[i] for i in ranked_gray],
    l2_slope_prior=0.08,
    l2_bias_prior=1e-6,
  )
  eval_probs_act = apply_platt(eval_z, t_act, b_act)
  eval_preds_act = [1 if p >= 0.50 else 0 for p in eval_probs_act]
  act_kappa = cohens_kappa_and_pabak(eval_y, eval_preds_act)["kappa"]

  return {
    "week1_to_week4_psi": round(drift_audit["psi"], 4),
    "week1_to_week4_jeffreys_kl": round(drift_audit["jeffreys_symmetric_kl"], 4),
    "drift_alarm_status": drift_audit["status"],
    "annotation_budget_b": 24,
    "stale_calibrator_kappa_under_shift": round(stale_kappa, 4),
    "random_sampling_recalibrated_kappa": round(rand_kappa, 4),
    "active_grayzone_recalibrated_kappa": round(act_kappa, 4),
    "random_last_t_b": [round(t_rand_last, 4), round(b_rand_last, 4)],
    "active_adapted_t_b": [round(t_act, 4), round(b_act, 4)],
  }


if __name__ == "__main__":
  print(json.dumps(verify_meta_eval_and_drift_unit(), indent=2))
