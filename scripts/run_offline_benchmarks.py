#!/usr/bin/env python3
"""Zero-dependency offline benchmark & verification runner for `rie-eval` v1.0.0.

Builds `rie-eval` in debug or release profile, executes all offline golden parity checks
and microbenchmarks (L1/Cache/L2/Candle Jev/Burn Flex Jev/Davidson-BT/RAG+TEDS/Agent FSM/
4-tier cascade), verifies strict cross-language error bounds, records stripped binary size,
and optionally writes `benchmarks/offline_metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT / "benchmarks" / "offline_metrics.json"


def run_cmd(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
  return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)


def get_rustc_version() -> str:
  res = run_cmd(["rustc", "--version"], ROOT)
  return res.stdout.strip() if res.returncode == 0 else "unknown"


def resolve_binary_path(profile: str) -> Path:
  meta = run_cmd(["cargo", "metadata", "--no-deps", "--format-version", "1"], ROOT)
  if meta.returncode != 0:
    raise RuntimeError(f"cargo metadata failed: {meta.stderr}")
  target_dir = Path(json.loads(meta.stdout)["target_directory"])
  subdir = "release" if profile == "release" else "debug"
  exe = "rie-eval.exe" if os.name == "nt" else "rie-eval"
  return target_dir / subdir / exe


def main() -> int:
  parser = argparse.ArgumentParser(description="Run rie-eval offline benchmark & parity suite.")
  parser.add_argument(
    "--profile",
    choices=("debug", "release"),
    default="release",
    help="Cargo build profile (default: release).",
  )
  parser.add_argument(
    "--verify-only",
    action="store_true",
    help="Run fast CI verification without updating benchmarks/offline_metrics.json.",
  )
  parser.add_argument("--iterations", type=int, default=None)
  parser.add_argument(
    "--output",
    type=Path,
    default=LEDGER_PATH,
    help="Ledger JSON output path (ignored when --verify-only is set).",
  )
  args = parser.parse_args()

  build_cmd = ["cargo", "build", "-p", "rie-eval", "--bin", "rie-eval"]
  if args.profile == "release":
    build_cmd.append("--release")

  t_build = time.monotonic()
  build_res = run_cmd(build_cmd, ROOT)
  build_secs = time.monotonic() - t_build
  if build_res.returncode != 0:
    sys.stderr.write(build_res.stdout)
    sys.stderr.write(build_res.stderr)
    return build_res.returncode

  bin_path = resolve_binary_path(args.profile)
  binary_bytes = bin_path.stat().st_size

  bench_cmd = [str(bin_path), "bench", "--json"]
  if args.verify_only:
    bench_cmd.append("--verify-only")
  if args.iterations is not None:
    bench_cmd.extend(["--iterations", str(args.iterations)])

  t_run = time.monotonic()
  bench_res = run_cmd(bench_cmd, ROOT)
  run_secs = time.monotonic() - t_run
  if bench_res.returncode != 0:
    sys.stderr.write(bench_res.stdout)
    sys.stderr.write(bench_res.stderr)
    return bench_res.returncode

  metrics = json.loads(bench_res.stdout)
  gp = metrics["golden_parity"]

  assert metrics["all_gates_passed"] is True, "Benchmark gate failed"
  assert gp["candle_calibrated_prob_max_err"] < 1e-6
  assert gp["burn_calibrated_prob_max_err"] < 1e-6
  assert gp["davidson_bt_theta_max_err"] < 1e-9
  assert gp["pass_k_max_abs_err"] < 1e-12
  assert gp["krippendorff_ordinal_abs_err"] < 1e-12
  assert gp["psi_minus_jeffreys_abs_err"] < 1e-12
  assert gp["cascade_all_tiers_matched"] is True
  assert gp["cascade_cache_hits"] == 1
  assert gp["cascade_kappa"] >= 0.99

  envelope = {
    "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "profile": args.profile,
    "rustc": get_rustc_version(),
    "platform": f"{platform.system()} {platform.machine()}",
    "cpu_count": os.cpu_count() or 1,
    "binary_bytes": binary_bytes,
    "binary_mib": round(binary_bytes / (1024.0 * 1024.0), 2),
    "build_elapsed_s": round(build_secs, 2),
    "suite_wall_s": round(run_secs, 2),
    "metrics": metrics,
  }

  print(
    f"[rie-eval-bench:{args.profile}] PASS in {run_secs:.2f}s | "
    f"bin={envelope['binary_mib']} MiB | "
    f"L1={metrics['l1_gate_and_provenance']['mean_us']:.2f}us | "
    f"CacheHit={metrics['sha256_cache_hit']['mean_us']:.3f}us | "
    f"CandleJev={metrics['l3a_candle_jev_batch16']['mean_us']:.2f}us/item | "
    f"BurnFlexJev={metrics['l3a_burn_flex_jev_batch16']['mean_us']:.2f}us/item | "
    f"BT132={metrics['davidson_bt_mle_132_matches']['mean_us']:.2f}us | "
    f"TEDS+RAG={metrics['rag_alce_and_teds']['mean_us']:.2f}us | "
    f"AgentFSM={metrics['agent_pathology_and_outcome_diff']['mean_us']:.2f}us"
  )

  if not args.verify_only:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
      json.dumps(envelope, indent=2, ensure_ascii=False) + "\n",
      encoding="utf-8",
    )
    print(f"Wrote ledger to {args.output}")

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
