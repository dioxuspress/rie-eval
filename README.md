# rie-eval

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/dioxuspress/rie-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/rie-eval/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](https://www.rust-lang.org/)
[![Zero unwrap()](https://img.shields.io/badge/unwrap()%2Fexpect()-0_denied-brightgreen.svg)](Cargo.toml)

**Zero-`unwrap()`, offline-verifiable Pure-Rust 4-Tier LLM & Agent Evaluation and Conformal Guardrail Engine**—combining **L1 deterministic gates** (strict `deny_unknown_fields` JSON schema, read-only SQL verifier, unit-aware canonical quantity & citation provenance, `SHA-256` idempotent caching), **L2 lexical & domain kernels** (mixed CJK/technical tokenizer, rolling-DP `ROUGE-L`, Okapi `BM25`, multiplicative clause-polarity diff, `nDCG@k`/ALCE RAG audit, pure-Rust HTML DOM + exact Zhang-Shasha `TEDS`, `O(T)` Agent pathology FSM & Merkle Outcome State Diff), **L3A dual-engine native Rust `Jev` expected-value judge heads** (**Candle `0.11.0`** + **Burn `0.22.1 Flex`**) with **MAP Platt calibration & Mondrian Split Conformal dual thresholds** $(\tau_{\text{low}}, \tau_{\text{high}})$, **L3B Tokio two-tier `Semaphore` grey-zone escalation**, and **L4 statistical meta-evaluation** (`Rogan-Gladen`, `PPI++`, exact paired McNemar, stratified paired Bootstrap, tie-aware `Davidson-Bradley-Terry` MLE, overflow-free `Pass@k` / `Pass^k` MVUE, Cohen's $\kappa$ / PABAK, missing-data Krippendorff's $\alpha$, and `PSI / Jeffreys KL` drift probes).

`rie-eval` is organized along real dependency boundaries into a **3-crate Rust 2024 Cargo Workspace** (`rie-eval-core` with zero ML/async/HTTP dependencies, `rie-eval-jev` isolating Candle & Burn tensor engines, and `rie-eval` unifying the Tokio 4-tier cascade runtime, PyTorch L4 golden verifier, and 7-subcommand production CLI in a **`5.94 MiB`** stripped Release binary). Every crate enforces workspace-wide `clippy::unwrap_used = "deny"`, `clippy::expect_used = "deny"`, `clippy::undocumented_unsafe_blocks = "deny"`, and `rust::unsafe_op_in_unsafe_fn = "deny"`. All **16 offline unit & integration tests** plus the full PyTorch L4 IEEE-754 FP32 golden parity and Release benchmark suite run 100% offline with zero Python runtime, zero external API keys, and zero network calls.

- **Companion 8-Chapter / 32-Lesson Column (Chinese)**: [LLM & Agent Evaluation Systems in Practice](https://rustineverything.app/course/ai-evaluation)
- **Paired Autonomous Agent Runtime**: [`dioxuspress/rie-agent`](https://github.com/dioxuspress/rie-agent) (`rie-agent × rie-eval` closed-loop guardrails)
- **Engineering Case Study**: [rustineverything.app/case/rie-agent-eval](https://rustineverything.app/case/rie-agent-eval)
- **Math & Rust Source Guides**: [Calibration & ECE](https://rustineverything.app/ai/math/proper-scoring-calibration-ece) · [Bradley-Terry & nDCG](https://rustineverything.app/ai/math/bradley-terry-plackett-luce-ndcg) · [`burn`](https://rustineverything.app/docs/burn) · [`candle`](https://rustineverything.app/docs/candle) · [`tokio`](https://rustineverything.app/docs/tokio) · [`reqwest`](https://rustineverything.app/docs/reqwest) · [`tantivy`](https://rustineverything.app/docs/tantivy)

---

## Architecture Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/arch.light.svg">
  <img alt="rie-eval v1.0.0 Pure-Rust 4-Tier LLM and Agent Evaluation and Conformal Guardrail Architecture" src="docs/images/arch.light.svg">
</picture>

---

## Workspace Map (3 Decoupled Crates)

| Crate | Boundary & Responsibility | Zero-Coupling Guarantee | Tests |
| :--- | :--- | :--- | :---: |
| [`rie-eval-core`](crates/rie-eval-core) | Pure-Rust deterministic evaluation & statistical kernel: L1 strict schema/SQL/unit-aware numeric & citation provenance + `Sha256EvalCache`; L2 CJK/code tokenizer, EM, Token-F1, `ROUGE-L`, Okapi `BM25`, double-negation polarity diff; RAG `nDCG@k`/MRR/ALCE + pure-Rust HTML DOM & Zhang-Shasha `TEDS` + 2D `IoU`/`GIoU`; `O(T)` Agent pathology FSM & Merkle Outcome State Diff; `Rogan-Gladen`, `PPI++`, Wilson/McNemar/MDE/Stratified Bootstrap, MAP Platt, ECE/Brier/AURC, Mondrian Conformal, `Davidson-BT` MLE, `Pass@k`/`Pass^k` MVUE, $\kappa$/PABAK/Krippendorff's $\alpha$, `PSI`/`Jeffreys KL` | **Only `serde`, `serde_json`, `sha2`** — zero `burn`, `candle`, `tokio`, `reqwest`, `regex`, or `rand` (enforced in CI via `cargo tree`) | `12` unit |
| [`rie-eval-jev`](crates/rie-eval-jev) | Native dual-engine L3A multi-aspect `Jev` expected-value judge heads (`CandleMultiAspectJev` on **Candle `0.11.0`** + `BurnMultiAspectJev` on **Burn `0.22.1 Flex`**) with 2-parameter Platt calibration and Mondrian split conformal parity checks | **Zero `tokio` / `reqwest` dependency** (`cargo check -p rie-eval-jev`) | `1` unit |
| [`rie-eval`](crates/rie-eval) | Tokio two-tier `Semaphore` 4-tier short-circuit cascade runtime, `HttpL3bJudgeClient` (`reqwest` `rustls-tls`, `.no_proxy()` local test helper), CI PR Markdown regression gate, NVIDIA L4 PyTorch golden fixture verifier (`fixtures/rie_eval_v1_golden_fixture.json`), offline benchmark suite, and 7-subcommand production CLI (`5.94 MiB` stripped Release binary) | Composes `rie-eval-core` + `rie-eval-jev` at the runtime edge | `3` lib/E2E |

---

## Verified PyTorch L4 Golden Parity & Offline Release Benchmark Ledger

All metrics below are recorded directly in [`benchmarks/offline_metrics.json`](benchmarks/offline_metrics.json) from `python3 scripts/run_offline_benchmarks.py --profile release` (`rustc 1.101.0`, `100%` offline, `0` failures) and audited against the bundled NVIDIA L4 PyTorch IEEE-754 FP32 golden fixture ([`fixtures/rie_eval_v1_golden_fixture.json`](fixtures/rie_eval_v1_golden_fixture.json), exported by [`reference/python/export_rie_eval_v1_golden.py`](reference/python/export_rie_eval_v1_golden.py)):

### 1. Cross-Language Numerical Parity vs NVIDIA L4 `pytorch_2.14.1+cu130`

| Verification Kernel | Max Abs Error vs PyTorch L4 | Gate Threshold | Status |
| :--- | :---: | :---: | :---: |
| **L3A `Candle 0.11` Multi-Aspect `Jev` Calibrated Prob** | **`1.49 × 10⁻⁷`** | `< 1.0 × 10⁻⁶` | PASS |
| **L3A `Burn 0.22.1 Flex` Multi-Aspect `Jev` Calibrated Prob** | **`1.19 × 10⁻⁷`** | `< 1.0 × 10⁻⁶` | PASS |
| **`Candle` vs `Burn Flex` Dual-Engine Discrepancy** | **`1.49 × 10⁻⁷`** | `< 1.0 × 10⁻⁶` | PASS |
| **`Davidson-Bradley-Terry` 132-Match MLE (`theta` / `Elo`)** | **`5.55 × 10⁻¹⁷`** / **`0.0`** | `< 1.0 × 10⁻⁹` | PASS |
| **`Pass@k` / `Pass^k` MVUE (Overflow-Free Combinatorial)** | **`1.11 × 10⁻¹⁶`** | `< 1.0 × 10⁻¹²` | PASS |
| **Cohen's $\kappa$ / Missing-Data Krippendorff's $\alpha$ (Ordinal)** | **`0.0`** / **`1.11 × 10⁻¹⁶`** | `< 1.0 × 10⁻¹²` | PASS |
| **$\| \text{PSI} - \text{Jeffreys Symmetric KL} \|$ Identity** | **`1.11 × 10⁻¹⁶`** | `< 1.0 × 10⁻¹²` | PASS |
| **4-Tier Cascade Replay (9 Golden Cases + Mock L3B)** | **`9/9` matched · `κ = 1.0000`** | `cache_hits = 1`, `L3B = 22.2%` | PASS |

### 2. Native Rust Release Microbenchmarks & 10k-Item Funnel Economics

| Benchmark Stage | Release Mean Latency | Throughput | Notes |
| :--- | :---: | :---: | :--- |
| **L1 Strict Schema + SQL + Unit Provenance** | **`4.52 µs / item`** | `221,244 / s` | Unit equivalence (`49,152 KiB == 48 MiB`), `[1..=N]` citations |
| **`SHA-256` Idempotent Eval Cache Hit** | **`0.794 µs / lookup`** | `1,260,127 / s` | Exact deterministic short-circuit on repeated inputs |
| **L2 Okapi BM25 + ROUGE-L + Polarity Diff** | **`19.17 µs / item`** | `52,161 / s` | Double-negation equivalence + polarity-flip interception |
| **L3A `Candle 0.11` Multi-Aspect `Jev` (batch=16)** | **`2.82 µs / item`** | `354,052 / s` | 4-aspect × 5-level Softmax EV + Platt scaling |
| **L3A `Burn 0.22.1 Flex` Multi-Aspect `Jev` (batch=16)** | **`0.42 µs / item`** | `2,387,644 / s` | SIMD CPU backend; matches PyTorch L4 to `1.19e-7` |
| **`Davidson-BT` 132-Match Damped Newton MLE** | **`164.25 µs / solve`** | `6,088 / s` | Converges in 5 Newton steps (`grad_inf = 9.52e-15`) |
| **RAG `nDCG@k`/ALCE + Zhang-Shasha `TEDS`** | **`37.66 µs / item`** | `26,555 / s` | Shifted HTML table: `TEDS = 0.3552` vs `Token-F1 = 1.0000` |
| **Agent Pathology FSM + Outcome State Diff** | **`4.91 µs / traj`** | `203,650 / s` | Ping-Pong 2-cycle, blind retry, `test_*` tamper, Merkle diff |
| **10,000-Item 4-Tier Pyramid (`c=32` vs All-L3B)** | **`75.21 s`** vs `578.13 s` | **`$8.69`** vs `$65.00` | **`7.48×` cheaper** · **`7.69×` faster** · L3B only **`12.67%`** |
| **Stripped Release Binary (`rie-eval`)** | — | **`5.94 MiB`** | Single zero-Python binary bundling all 7 CLI subcommands |

---

## Quick Start (100% Offline)

### 1. Format, Strict Zero-`unwrap()` Clippy, 3-Crate Boundary & All 16 Tests

```bash
git clone https://github.com/dioxuspress/rie-eval.git && cd rie-eval
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo check -p rie-eval-core --all-targets
cargo check -p rie-eval-jev --all-targets
cargo test --workspace
```

### 2. Run the 7 Production CLI Subcommands

```bash
# Build stripped Release binary (5.94 MiB)
cargo build --release -p rie-eval --bin rie-eval

# 1) Full PyTorch L4 golden parity audit (dual-engine Jev + BT + Pass^k + κ/α + PSI + 4-tier cascade)
./target/release/rie-eval verify-golden

# 2) Run 4-tier short-circuit cascade & emit CI PR Markdown regression gate table
./target/release/rie-eval cascade --markdown

# 3) Solve tie-aware Davidson-Bradley-Terry MLE Elo leaderboard (supports --input <json>)
./target/release/rie-eval arena

# 4) Compute unbiased Pass@k vs Pass^k MVUE & expose Jensen's optimistic plug-in bias
./target/release/rie-eval pass-k --n 8 --c 6 --k 5

# 5) Run PSI / Jeffreys symmetric KL distribution drift probe (supports --input <json>)
./target/release/rie-eval drift

# 6) Run exact Zhang-Shasha HTML Table TEDS vs naive Bag-Token-F1 (supports --pred/@file --gt/@file)
./target/release/rie-eval teds --demo

# 7) Run offline microbenchmark & 10k-item funnel economics verifier
./target/release/rie-eval bench
```

### 3. Reproduce & Lock the Offline Benchmark Ledger

```bash
# Release microbenchmarks + parity gates -> updates benchmarks/offline_metrics.json
python3 scripts/run_offline_benchmarks.py --profile release

# Fast CI debug verification without mutating benchmarks/offline_metrics.json
python3 scripts/run_offline_benchmarks.py --profile debug --verify-only
```

---

## 8-Chapter Evaluation Invariants Covered

Every engineering trap analyzed in the companion 8-chapter column is implemented as a zero-`unwrap()` library kernel and verified by deterministic offline tests:

1. **L1 Programmatic Gates & Unit-Aware Provenance (`gates.rs`)**: Rejects unknown JSON fields, non-SELECT SQL, hallucinated URLs, out-of-range `[1..=N]` citations, canary leaks, and scale distortions (`ERR_UNIT_SCALE_DISTORTION`) while recognizing unit conversions (`49,152 KiB == 48 MiB`) and 1-step arithmetic derivations.
2. **L2 Lexical & Compositional Clause Polarity (`lexical.rs`)**: Mixed CJK/technical tokenizer, multiset Token-F1, `O(min(m,n))` rolling-DP `ROUGE-L`, Tantivy-compatible Okapi `BM25`, and multiplicative negation scope that distinguishes double-negation equivalence (`严禁关闭 == 必须开启`) from real polarity flips.
3. **Statistical Significance & Unbiased Estimation (`stats.rs`)**: `Rogan-Gladen` prevalence debiasing, `PPI++` variance-reduced confidence intervals, Wilson CI, overflow-safe log-gamma exact paired McNemar, MDE power, and deterministic `SplitMix64` stratified paired Bootstrap.
4. **Native L3A Dual-Engine `Jev` & Conformal Guardrails (`rie-eval-jev`, `stats.rs`)**: Isomorphic `Candle 0.11` & `Burn 0.22.1 Flex` 4×5 expected-value scoring heads, slope-regularized 2-parameter `MAP Platt` recalibration (rescuing W4 quantization judge drift), `ECE`/`Brier`/`NLL`/`AURC`, and finite-sample **Mondrian Split Conformal** $(\tau_{\text{low}}, \tau_{\text{high}})$ grey-zone deferral.
5. **RAG Quartet & Exact Zhang-Shasha `TEDS` (`rag_teds.rs`)**: `nDCG@k`, `MRR`, `Context Precision@K`, Markdown AST chunk-integrity audit (fenced code & table split protection), leave-one-out `ALCE` citation recall/precision, pure-Rust HTML table DOM parser + exact Zhang-Shasha tree edit distance (`TEDS` `0.3552` catching row shifts that fool `Bag-Token-F1 = 1.0000`), and 2D `IoU`/`GIoU`.
6. **Agent Trajectory Pathology & Outcome State Diff (`agent.rs`)**: Single-pass `O(T)` FSM catching Ping-Pong 2-cycles, blind retries (reset on workspace write), unauthorized writes before reads, and `test_*` tampering, paired with canonical key-sorted JSON and DB+FS Merkle SHA-256 Outcome State Diff.
7. **Arena Ranking, Continuous SLA & Meta-Eval Drift (`stats.rs`)**: Damped Newton-Raphson `Davidson-Bradley-Terry` MLE with native tie parameter $\nu$, overflow-free `Pass@k` / `Pass^k` MVUE eliminating Jensen's optimistic plug-in bias (`+0.1302` at `n=8, c=6, k=5`), Cohen's $\kappa$ / PABAK, missing-data Krippendorff's $\alpha$ (Nominal/Ordinal/Interval), and `PSI / Jeffreys KL` drift alarms.
8. **Tokio 4-Tier Short-Circuit Cascade & CI Gate (`cascade.rs`, `golden.rs`)**: Two-tier `Semaphore` concurrency isolation preventing slow L3B LLM judges from starving sub-microsecond L1/L2/L3A lanes, `.no_proxy()` ephemeral loopback mock L3B server for hermetic CI, and Markdown PR regression gating.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
