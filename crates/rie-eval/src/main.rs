//! Production CLI for `rie-eval` v1.0.0:
//!   verify-golden | cascade | arena | pass-k | drift | teds | bench

use std::env;
use std::fs;
use std::path::PathBuf;

use rie_eval::BoxResult;
use rie_eval::bench::run_offline_benchmark_suite;
use rie_eval::core::rag_teds::{compute_teds, naive_grid_em_and_token_f1};
use rie_eval::core::stats::{
  pass_at_k_mvue, pass_hat_k_mvue, pass_hat_k_plugin, psi_and_jeffreys_kl, solve_davidson_bt_mle,
};
use rie_eval::golden::{load_golden_fixture, resolve_default_fixture_path, run_full_verification};
use serde::{Deserialize, Serialize};

fn print_usage() {
  println!(
    "rie-eval {} — Pure-Rust Four-Tier LLM/Agent Evaluation & Conformal Guardrail Engine\n\n\
     USAGE:\n\
       rie-eval <SUBCOMMAND> [OPTIONS]\n\n\
     SUBCOMMANDS:\n\
       verify-golden [--fixture <path>] [--json]\n\
       cascade       [--fixture <path>] [--markdown | --json]\n\
       arena         [--fixture <path> | --input <json>] [--json]\n\
       pass-k        [--n <N> --c <C> --k <K> | --fixture <path>] [--json]\n\
       drift         [--fixture <path> | --input <json>] [--bins <B>] [--eps <E>] [--json]\n\
       teds          [--pred <html|@file> --gt <html|@file> | --demo] [--structure-only] [--json]\n\
       bench         [--fixture <path>] [--iterations <N>] [--verify-only] [--json]\n",
    env!("CARGO_PKG_VERSION")
  );
}

fn next_arg(args: &[String], idx: &mut usize, flag: &str) -> BoxResult<String> {
  *idx += 1;
  args.get(*idx).cloned().ok_or_else(|| format!("missing value for {flag}").into())
}

fn load_inline_or_file(spec: &str) -> BoxResult<String> {
  if let Some(path) = spec.strip_prefix('@') {
    Ok(fs::read_to_string(path)?)
  } else {
    Ok(spec.to_string())
  }
}

#[derive(Debug, Deserialize)]
struct ArenaInput {
  num_models: usize,
  #[serde(default = "default_l2_reg")]
  l2_reg: f64,
  matches: Vec<(usize, usize, String)>,
}

fn default_l2_reg() -> f64 {
  1e-4
}

#[derive(Debug, Deserialize)]
struct DriftInput {
  baseline: Vec<f64>,
  current: Vec<f64>,
  #[serde(default = "default_bins")]
  num_bins: usize,
  #[serde(default = "default_eps")]
  eps: f64,
}

fn default_bins() -> usize {
  10
}

fn default_eps() -> f64 {
  1e-6
}

#[derive(Debug, Serialize)]
struct PassKRow {
  n: usize,
  c: usize,
  k: usize,
  pass_at_k_mvue: f64,
  pass_hat_k_plugin: f64,
  pass_hat_k_mvue: f64,
  jensen_optimistic_bias: f64,
}

#[derive(Debug, Serialize)]
struct TedsCliOutput {
  teds: f64,
  teds_structure_only: f64,
  grid_coord_em: f64,
  bag_token_f1: f64,
}

async fn cmd_verify_golden(args: &[String]) -> BoxResult<()> {
  let mut fixture = resolve_default_fixture_path();
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--json" => json_mode = true,
      other => return Err(format!("unknown flag for verify-golden: {other}").into()),
    }
    i += 1;
  }

  let report = run_full_verification(&fixture).await?;
  if json_mode {
    println!("{}", serde_json::to_string_pretty(&report)?);
  } else {
    println!(
      "PASS rie-eval {} | backend={} | sha256={}..\n\
       - Candle Jev max_err = {:.3e} | Burn Flex Jev max_err = {:.3e} | Candle vs Burn = {:.3e}\n\
       - Davidson-BT theta max_err = {:.3e} | Elo max_err = {:.3e}\n\
       - Pass@k/Pass^k max_err = {:.3e} | Krippendorff ordinal err = {:.3e} | PSI-Jeffreys err = {:.3e}\n\
       - Cascade: {}/{} matched, kappa={:.4}, cache_hits={}",
      report.version,
      report.fixture_export_backend,
      &report.fixture_sha256[..16],
      report.jev_dual_engine_parity.candle_calibrated_prob_max_err,
      report.jev_dual_engine_parity.burn_calibrated_prob_max_err,
      report.jev_dual_engine_parity.candle_vs_burn_prob_max_err,
      report.davidson_bt_theta_max_err,
      report.davidson_bt_elo_max_err,
      report.pass_k_max_abs_err,
      report.krippendorff_ordinal_abs_err,
      report.psi_minus_jeffreys_abs_err,
      report.cascade_audit.total_cases,
      report.cascade_audit.total_cases,
      report.cascade_audit.cohens_kappa,
      report.cascade_audit.cache_hits,
    );
  }
  Ok(())
}

async fn cmd_cascade(args: &[String]) -> BoxResult<()> {
  let mut fixture = resolve_default_fixture_path();
  let mut markdown_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--markdown" => markdown_mode = true,
      "--json" => markdown_mode = false,
      other => return Err(format!("unknown flag for cascade: {other}").into()),
    }
    i += 1;
  }

  let report = run_full_verification(&fixture).await?;
  if markdown_mode {
    print!("{}", report.cascade_audit.markdown_pr_report);
  } else {
    println!("{}", serde_json::to_string_pretty(&report.cascade_audit)?);
  }
  Ok(())
}

fn cmd_arena(args: &[String]) -> BoxResult<()> {
  let mut fixture = resolve_default_fixture_path();
  let mut input_path: Option<PathBuf> = None;
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--input" => input_path = Some(PathBuf::from(next_arg(args, &mut i, "--input")?)),
      "--json" => json_mode = true,
      other => return Err(format!("unknown flag for arena: {other}").into()),
    }
    i += 1;
  }

  let sol = if let Some(path) = input_path {
    let raw = fs::read_to_string(path)?;
    let spec: ArenaInput = serde_json::from_str(&raw)?;
    solve_davidson_bt_mle(spec.num_models, &spec.matches, spec.l2_reg)?
  } else {
    let (bundle, _) = load_golden_fixture(&fixture)?;
    let bt = &bundle.davidson_bt_arena;
    solve_davidson_bt_mle(bt.num_models, &bt.matches, bt.l2_reg)?
  };

  if json_mode {
    println!("{}", serde_json::to_string_pretty(&sol)?);
  } else {
    println!(
      "Davidson-Bradley-Terry MLE converged in {} Newton steps (grad_inf={:.3e}, tie_nu={:.6}):",
      sol.newton_steps, sol.grad_inf_norm, sol.tie_nu
    );
    for (idx, (&theta, &elo)) in sol.centered_thetas.iter().zip(sol.elo_ratings.iter()).enumerate()
    {
      println!("  model_{idx}: Elo={elo:7.2}  theta={theta:+.6}");
    }
  }
  Ok(())
}

fn cmd_pass_k(args: &[String]) -> BoxResult<()> {
  let mut fixture = resolve_default_fixture_path();
  let mut n_opt: Option<usize> = None;
  let mut c_opt: Option<usize> = None;
  let mut k_opt: Option<usize> = None;
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--n" => n_opt = Some(next_arg(args, &mut i, "--n")?.parse()?),
      "--c" => c_opt = Some(next_arg(args, &mut i, "--c")?.parse()?),
      "--k" => k_opt = Some(next_arg(args, &mut i, "--k")?.parse()?),
      "--json" => json_mode = true,
      other => return Err(format!("unknown flag for pass-k: {other}").into()),
    }
    i += 1;
  }

  let pairs: Vec<(usize, usize, usize)> = match (n_opt, c_opt, k_opt) {
    (Some(n), Some(c), Some(k)) => vec![(n, c, k)],
    (None, None, None) => {
      let (bundle, _) = load_golden_fixture(&fixture)?;
      bundle.pass_k_vectors.iter().map(|v| (v.n, v.c, v.k)).collect()
    }
    _ => return Err("specify all of --n, --c, --k together, or omit them to use --fixture".into()),
  };

  let mut rows = Vec::with_capacity(pairs.len());
  for (n, c, k) in pairs {
    let p_at = pass_at_k_mvue(n, c, k)?;
    let p_hat_pl = pass_hat_k_plugin(n, c, k)?;
    let p_hat_mv = pass_hat_k_mvue(n, c, k)?;
    rows.push(PassKRow {
      n,
      c,
      k,
      pass_at_k_mvue: p_at,
      pass_hat_k_plugin: p_hat_pl,
      pass_hat_k_mvue: p_hat_mv,
      jensen_optimistic_bias: p_hat_pl - p_hat_mv,
    });
  }

  if json_mode {
    println!("{}", serde_json::to_string_pretty(&rows)?);
  } else {
    println!("| n | c | k | Pass@k (MVUE) | Pass^k (Plug-in) | Pass^k (MVUE) | Jensen Bias |");
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rows {
      println!(
        "| {} | {} | {} | {:.6} | {:.6} | {:.6} | {:+.6} |",
        r.n,
        r.c,
        r.k,
        r.pass_at_k_mvue,
        r.pass_hat_k_plugin,
        r.pass_hat_k_mvue,
        r.jensen_optimistic_bias
      );
    }
  }
  Ok(())
}

fn cmd_drift(args: &[String]) -> BoxResult<()> {
  let mut fixture = resolve_default_fixture_path();
  let mut input_path: Option<PathBuf> = None;
  let mut bins_override: Option<usize> = None;
  let mut eps_override: Option<f64> = None;
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--input" => input_path = Some(PathBuf::from(next_arg(args, &mut i, "--input")?)),
      "--bins" => bins_override = Some(next_arg(args, &mut i, "--bins")?.parse()?),
      "--eps" => eps_override = Some(next_arg(args, &mut i, "--eps")?.parse()?),
      "--json" => json_mode = true,
      other => return Err(format!("unknown flag for drift: {other}").into()),
    }
    i += 1;
  }

  let report = if let Some(path) = input_path {
    let raw = fs::read_to_string(path)?;
    let spec: DriftInput = serde_json::from_str(&raw)?;
    psi_and_jeffreys_kl(
      &spec.baseline,
      &spec.current,
      bins_override.unwrap_or(spec.num_bins),
      eps_override.unwrap_or(spec.eps),
    )?
  } else {
    let (bundle, _) = load_golden_fixture(&fixture)?;
    let mf = &bundle.meta_eval_golden;
    psi_and_jeffreys_kl(
      &mf.psi_baseline,
      &mf.psi_current,
      bins_override.unwrap_or(mf.psi_num_bins),
      eps_override.unwrap_or(mf.psi_eps),
    )?
  };

  if json_mode {
    println!("{}", serde_json::to_string_pretty(&report)?);
  } else {
    println!(
      "Drift status={:?} | PSI={:.6} | Jeffreys_KL={:.6} | |PSI-KL|={:.3e}",
      report.status, report.psi, report.jeffreys_symmetric_kl, report.psi_minus_jeffreys_abs_err
    );
  }
  Ok(())
}

fn cmd_teds(args: &[String]) -> BoxResult<()> {
  let mut pred_arg: Option<String> = None;
  let mut gt_arg: Option<String> = None;
  let mut demo = false;
  let mut structure_only = false;
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--pred" => pred_arg = Some(next_arg(args, &mut i, "--pred")?),
      "--gt" => gt_arg = Some(next_arg(args, &mut i, "--gt")?),
      "--demo" => demo = true,
      "--structure-only" => structure_only = true,
      "--json" => json_mode = true,
      other => return Err(format!("unknown flag for teds: {other}").into()),
    }
    i += 1;
  }

  let (pred_html, gt_html) = if demo || (pred_arg.is_none() && gt_arg.is_none()) {
    (
      "<table><tr><td>模型</td><td>L4 推理指标</td><td>延迟</td><td>准确率</td></tr>\
       <tr><td>Qwen3-1.7B</td><td>413.1ms</td></tr>\
       <tr><td>Qwen3-4B</td><td>87.5%</td></tr>\
       <tr><td>36.2ms</td><td>85.3%</td></tr></table>"
        .to_string(),
      "<table><tr><th rowspan='2'>模型</th><th colspan='2'>L4 推理指标</th></tr>\
       <tr><th>延迟</th><th>准确率</th></tr>\
       <tr><td>Qwen3-1.7B</td><td>36.2ms</td><td>85.3%</td></tr>\
       <tr><td>Qwen3-4B</td><td>413.1ms</td><td>87.5%</td></tr></table>"
        .to_string(),
    )
  } else {
    let p_spec = pred_arg.ok_or("missing --pred <html|@file>")?;
    let g_spec = gt_arg.ok_or("missing --gt <html|@file>")?;
    (load_inline_or_file(&p_spec)?, load_inline_or_file(&g_spec)?)
  };

  let teds = compute_teds(&pred_html, &gt_html, structure_only);
  let teds_struct = compute_teds(&pred_html, &gt_html, true);
  let base = naive_grid_em_and_token_f1(&pred_html, &gt_html);
  let out = TedsCliOutput {
    teds,
    teds_structure_only: teds_struct,
    grid_coord_em: base.grid_coord_em,
    bag_token_f1: base.bag_token_f1,
  };

  if json_mode {
    println!("{}", serde_json::to_string_pretty(&out)?);
  } else {
    println!(
      "TEDS={:.4} | TEDS-Struct={:.4} | Grid-EM={:.4} | Bag-Token-F1={:.4}",
      out.teds, out.teds_structure_only, out.grid_coord_em, out.bag_token_f1
    );
  }
  Ok(())
}

async fn cmd_bench(args: &[String]) -> BoxResult<()> {
  let mut fixture = resolve_default_fixture_path();
  let mut iterations: Option<usize> = None;
  let mut verify_only = false;
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--iterations" => iterations = Some(next_arg(args, &mut i, "--iterations")?.parse()?),
      "--verify-only" => verify_only = true,
      "--json" => json_mode = true,
      other => return Err(format!("unknown flag for bench: {other}").into()),
    }
    i += 1;
  }

  let report = run_offline_benchmark_suite(&fixture, iterations, verify_only).await?;
  if !report.all_gates_passed {
    return Err("offline benchmark gate assertions failed".into());
  }
  if json_mode {
    println!("{}", serde_json::to_string_pretty(&report)?);
  } else {
    println!(
      "PASS rie-eval bench | L1={:.2}us | CacheHit={:.2}us | L2={:.2}us | CandleJev={:.2}us/item | BurnJev={:.2}us/item | BT132={:.2}us | TEDS+RAG={:.2}us | AgentFSM={:.2}us | 10k-Pyramid={:.2}x cheaper, {:.2}x faster",
      report.l1_gate_and_provenance.mean_us,
      report.sha256_cache_hit.mean_us,
      report.l2_lexical_bm25_polarity.mean_us,
      report.l3a_candle_jev_batch16.mean_us,
      report.l3a_burn_flex_jev_batch16.mean_us,
      report.davidson_bt_mle_132_matches.mean_us,
      report.rag_alce_and_teds.mean_us,
      report.agent_pathology_and_outcome_diff.mean_us,
      report.pyramid_10k_economics.cost_reduction_ratio,
      report.pyramid_10k_economics.speedup_ratio,
    );
  }
  Ok(())
}

#[tokio::main]
async fn main() -> BoxResult<()> {
  let _ = tracing_subscriber::fmt()
    .with_env_filter(
      tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
    )
    .try_init();

  let argv: Vec<String> = env::args().skip(1).collect();
  let Some(cmd) = argv.first().map(String::as_str) else {
    print_usage();
    return Ok(());
  };
  let rest = &argv[1..];

  match cmd {
    "verify-golden" => cmd_verify_golden(rest).await,
    "cascade" => cmd_cascade(rest).await,
    "arena" => cmd_arena(rest),
    "pass-k" => cmd_pass_k(rest),
    "drift" => cmd_drift(rest),
    "teds" => cmd_teds(rest),
    "bench" => cmd_bench(rest).await,
    "-h" | "--help" | "help" => {
      print_usage();
      Ok(())
    }
    "-V" | "--version" => {
      println!("rie-eval {}", env!("CARGO_PKG_VERSION"));
      Ok(())
    }
    other => Err(format!("unknown subcommand '{other}' (run `rie-eval --help`)").into()),
  }
}
