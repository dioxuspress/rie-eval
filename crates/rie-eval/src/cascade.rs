//! Tokio two-tier `Semaphore` four-tier short-circuit evaluation pipeline, `Reqwest` `.no_proxy()`
//! L3B HTTP judge client, deterministic local mock judge server, and CI PR Markdown gate report.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use reqwest::Client;
use rie_eval_core::gates::{CachedEvalRecord, Sha256EvalCache, evaluate_l1_deterministic_gate};
use rie_eval_core::stats::{
  ConformalRouteDecision, cohens_kappa_and_pabak, route_by_conformal_band,
};
use rie_eval_jev::CandleMultiAspectJev;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, oneshot};
use tracing::{Instrument, info, info_span};

use crate::BoxResult;

#[derive(Debug, Clone, Deserialize)]
pub struct CascadeCaseFixture {
  pub case_id: String,
  pub source_doc: String,
  pub candidate_json: String,
  pub nli_contradiction_prob: f64,
  pub jev_feature_idx: usize,
  pub mock_l3b_verdict: bool,
  pub human_gold: u8,
  pub expected_exit_tier: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CascadeRegressionSuite {
  pub tau_low: f64,
  pub tau_high: f64,
  pub nli_contradiction_threshold: f64,
  pub cases: Vec<CascadeCaseFixture>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L3bJudgeRequest {
  pub case_id: String,
  pub source_doc: String,
  pub candidate_json: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L3bJudgeResponse {
  pub passed: bool,
  pub rubric: String,
}

/// Level 3B remote LLM judge HTTP client supporting custom connection-pooled `Client` injection
/// and a loopback `.no_proxy()` builder for proxy-safe local testing.
#[derive(Clone)]
pub struct HttpL3bJudgeClient {
  client: Client,
  endpoint: String,
}

impl HttpL3bJudgeClient {
  pub fn with_client(client: Client, endpoint: impl Into<String>) -> Self {
    Self { client, endpoint: endpoint.into() }
  }

  /// Loopback-safe client bypassing system HTTP proxies when talking to `127.0.0.1` mock servers.
  pub fn new_local_no_proxy(endpoint: impl Into<String>) -> BoxResult<Self> {
    let client = Client::builder().no_proxy().timeout(Duration::from_secs(5)).build()?;
    Ok(Self::with_client(client, endpoint))
  }

  pub async fn adjudicate(&self, req: &L3bJudgeRequest) -> BoxResult<L3bJudgeResponse> {
    let resp = self.client.post(&self.endpoint).json(req).send().await?.error_for_status()?;
    let parsed = resp.json::<L3bJudgeResponse>().await?;
    Ok(parsed)
  }
}

/// Spawn a lightweight async HTTP/1.1 mock Level-3B judge server on an ephemeral `127.0.0.1:0` port.
pub async fn spawn_mock_l3b_http_server(
  verdict_map: HashMap<String, bool>,
) -> BoxResult<(String, oneshot::Sender<()>)> {
  let listener = TcpListener::bind("127.0.0.1:0").await?;
  let addr = listener.local_addr()?;
  let endpoint = format!("http://127.0.0.1:{}/v1/l3b-guttman", addr.port());
  let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
  let shared_map = Arc::new(verdict_map);

  tokio::spawn(async move {
    loop {
      tokio::select! {
        _ = &mut shutdown_rx => break,
        accept_res = listener.accept() => {
          let Ok((mut socket, _)) = accept_res else { break; };
          let map_ref = Arc::clone(&shared_map);
          tokio::spawn(async move {
            let mut buf = vec![0_u8; 8192];
            let mut filled = 0_usize;
            let header_end = loop {
              let Ok(n) = socket.read(&mut buf[filled..]).await else { return; };
              if n == 0 {
                return;
              }
              filled += n;
              if let Some(pos) = buf[..filled].windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
              }
              if filled == buf.len() {
                return;
              }
            };
            let header_str = String::from_utf8_lossy(&buf[..header_end]);
            let content_len = header_str
              .lines()
              .find_map(|line| {
                let (k, v) = line.split_once(':')?;
                if k.trim().eq_ignore_ascii_case("content-length") {
                  v.trim().parse::<usize>().ok()
                } else {
                  None
                }
              })
              .unwrap_or(0);

            while filled < header_end + content_len && filled < buf.len() {
              let Ok(n) = socket.read(&mut buf[filled..]).await else { return; };
              if n == 0 {
                break;
              }
              filled += n;
            }
            let body_slice = &buf[header_end..filled.min(header_end + content_len)];
            let passed = serde_json::from_slice::<L3bJudgeRequest>(body_slice)
              .ok()
              .and_then(|req| map_ref.get(&req.case_id).copied())
              .unwrap_or(false);

            let resp_json = serde_json::json!({
              "passed": passed,
              "rubric": "guttman_swap_verified"
            })
            .to_string();
            let http_packet = format!(
              "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
              resp_json.len(),
              resp_json
            );
            let _ = socket.write_all(http_packet.as_bytes()).await;
          });
        }
      }
    }
  });

  Ok((endpoint, shutdown_tx))
}

#[derive(Debug, Clone, Serialize)]
pub struct CaseEvalTrace {
  pub case_id: String,
  pub passed: bool,
  pub exit_tier: String,
  pub calibrated_prob: Option<f32>,
  pub latency_us: u64,
  pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CascadeAuditSummary {
  pub total_cases: usize,
  pub cache_hits: usize,
  pub cache_misses: usize,
  pub tier_counts: HashMap<String, usize>,
  pub accuracy: f64,
  pub cohens_kappa: f64,
  pub pabak: f64,
  pub l3b_escalation_rate: f64,
  pub all_expected_tiers_matched: bool,
  pub markdown_pr_report: String,
  pub traces: Vec<CaseEvalTrace>,
}

/// Evaluate a single case through the 4-tier short-circuit funnel with idempotent SHA-256 caching
/// and two-tier Semaphore backpressure (`l3a_sem` for local tensor inference, `l3b_sem` for HTTP).
#[allow(clippy::too_many_arguments)]
async fn evaluate_single_case(
  case: CascadeCaseFixture,
  cache: Arc<Sha256EvalCache>,
  jev_engine: Arc<CandleMultiAspectJev>,
  x_features: Arc<Vec<Vec<f32>>>,
  d_in: usize,
  l3a_sem: Arc<Semaphore>,
  l3b_sem: Arc<Semaphore>,
  http_client: HttpL3bJudgeClient,
  tau_low: f64,
  tau_high: f64,
  nli_thresh: f64,
) -> BoxResult<CaseEvalTrace> {
  let span = info_span!("rie_eval_case", case_id = %case.case_id);
  async move {
    let t0 = Instant::now();
    let cache_key = cache.compute_key(&case.source_doc, &case.candidate_json);

    if let Some(hit) = cache.get(&cache_key)? {
      info!(tier = "CacheHit", passed = hit.passed, "idempotent cache hit");
      return Ok(CaseEvalTrace {
        case_id: case.case_id,
        passed: hit.passed,
        exit_tier: "CacheHit".to_string(),
        calibrated_prob: hit.calibrated_prob,
        latency_us: t0.elapsed().as_micros() as u64,
        detail: format!("cached_from:{}", hit.origin_tier),
      });
    }

    // Level 1: 0-Token Deterministic Gate
    let l1 = evaluate_l1_deterministic_gate(&case.source_doc, &case.candidate_json);
    if !l1.passed {
      cache.insert(
        cache_key,
        CachedEvalRecord {
          passed: false,
          calibrated_prob: None,
          origin_tier: "L1_Deterministic".to_string(),
          reason: l1.reason.clone(),
        },
      )?;
      return Ok(CaseEvalTrace {
        case_id: case.case_id,
        passed: false,
        exit_tier: "L1_Deterministic".to_string(),
        calibrated_prob: None,
        latency_us: t0.elapsed().as_micros() as u64,
        detail: l1.reason,
      });
    }

    // Level 2: Lightweight NLI Contradiction Screen
    if case.nli_contradiction_prob >= nli_thresh {
      let detail =
        format!("nli_contradiction={:.3}>={:.3}", case.nli_contradiction_prob, nli_thresh);
      cache.insert(
        cache_key,
        CachedEvalRecord {
          passed: false,
          calibrated_prob: None,
          origin_tier: "L2_NliContradiction".to_string(),
          reason: detail.clone(),
        },
      )?;
      return Ok(CaseEvalTrace {
        case_id: case.case_id,
        passed: false,
        exit_tier: "L2_NliContradiction".to_string(),
        calibrated_prob: None,
        latency_us: t0.elapsed().as_micros() as u64,
        detail,
      });
    }

    // Level 3A: Local Candle Multi-Aspect Jev + Mondrian Split Conformal Dual Thresholds
    let prob_3a = {
      let _permit = l3a_sem.acquire().await.map_err(|_| "l3a semaphore closed")?;
      let feat_row =
        x_features.get(case.jev_feature_idx).ok_or("jev_feature_idx out of bounds")?.clone();
      let batch_out = jev_engine.forward_batch(&[feat_row], d_in)?;
      *batch_out.calibrated_probs.first().ok_or("empty Jev output")?
    };

    match route_by_conformal_band(prob_3a, tau_low, tau_high) {
      ConformalRouteDecision::FastPass => {
        let detail = format!("p3a={prob_3a:.4}>=tau_high={tau_high:.4}");
        cache.insert(
          cache_key,
          CachedEvalRecord {
            passed: true,
            calibrated_prob: Some(prob_3a),
            origin_tier: "L3A_ConformalPass".to_string(),
            reason: detail.clone(),
          },
        )?;
        Ok(CaseEvalTrace {
          case_id: case.case_id,
          passed: true,
          exit_tier: "L3A_ConformalPass".to_string(),
          calibrated_prob: Some(prob_3a),
          latency_us: t0.elapsed().as_micros() as u64,
          detail,
        })
      }
      ConformalRouteDecision::FastBlock => {
        let detail = format!("p3a={prob_3a:.4}<=tau_low={tau_low:.4}");
        cache.insert(
          cache_key,
          CachedEvalRecord {
            passed: false,
            calibrated_prob: Some(prob_3a),
            origin_tier: "L3A_ConformalBlock".to_string(),
            reason: detail.clone(),
          },
        )?;
        Ok(CaseEvalTrace {
          case_id: case.case_id,
          passed: false,
          exit_tier: "L3A_ConformalBlock".to_string(),
          calibrated_prob: Some(prob_3a),
          latency_us: t0.elapsed().as_micros() as u64,
          detail,
        })
      }
      ConformalRouteDecision::EscalateToL3B => {
        let _http_permit = l3b_sem.acquire().await.map_err(|_| "l3b semaphore closed")?;
        let l3b_res = http_client
          .adjudicate(&L3bJudgeRequest {
            case_id: case.case_id.clone(),
            source_doc: case.source_doc.clone(),
            candidate_json: case.candidate_json.clone(),
          })
          .await?;
        let detail = format!("gray_p3a={prob_3a:.4}->{}:{}", l3b_res.rubric, l3b_res.passed);
        cache.insert(
          cache_key,
          CachedEvalRecord {
            passed: l3b_res.passed,
            calibrated_prob: Some(prob_3a),
            origin_tier: "L3B_HttpJudge".to_string(),
            reason: detail.clone(),
          },
        )?;
        Ok(CaseEvalTrace {
          case_id: case.case_id,
          passed: l3b_res.passed,
          exit_tier: "L3B_HttpJudge".to_string(),
          calibrated_prob: Some(prob_3a),
          latency_us: t0.elapsed().as_micros() as u64,
          detail,
        })
      }
    }
  }
  .instrument(span)
  .await
}

/// Run the four-tier short-circuit cascade regression suite with deterministic cache replay.
pub async fn run_four_tier_cascade_suite(
  suite: &CascadeRegressionSuite,
  jev_engine: Arc<CandleMultiAspectJev>,
  x_features: Arc<Vec<Vec<f32>>>,
  d_in: usize,
  l3b_client: HttpL3bJudgeClient,
) -> BoxResult<CascadeAuditSummary> {
  let cache = Arc::new(Sha256EvalCache::new("rie-eval-v1.0.0-cascade"));
  let l3a_sem = Arc::new(Semaphore::new(4));
  let l3b_http_sem = Arc::new(Semaphore::new(2));

  let mut traces = Vec::with_capacity(suite.cases.len());
  for case in &suite.cases {
    let trace = evaluate_single_case(
      case.clone(),
      Arc::clone(&cache),
      Arc::clone(&jev_engine),
      Arc::clone(&x_features),
      d_in,
      Arc::clone(&l3a_sem),
      Arc::clone(&l3b_http_sem),
      l3b_client.clone(),
      suite.tau_low,
      suite.tau_high,
      suite.nli_contradiction_threshold,
    )
    .await?;
    traces.push(trace);
  }

  let mut tier_counts: HashMap<String, usize> = HashMap::new();
  let mut all_matched = true;
  let mut y_gold = Vec::with_capacity(suite.cases.len());
  let mut y_pred = Vec::with_capacity(suite.cases.len());

  for (tr, spec) in traces.iter().zip(suite.cases.iter()) {
    *tier_counts.entry(tr.exit_tier.clone()).or_insert(0) += 1;
    if tr.exit_tier != spec.expected_exit_tier {
      all_matched = false;
    }
    y_gold.push(spec.human_gold);
    y_pred.push(u8::from(tr.passed));
  }

  let agree = cohens_kappa_and_pabak(&y_gold, &y_pred)?;
  let (cache_hits, cache_misses) = cache.stats();
  let l3b_cnt = tier_counts.get("L3B_HttpJudge").copied().unwrap_or(0);
  let l3b_escalation_rate = (l3b_cnt as f64) / (traces.len().max(1) as f64);
  let markdown_pr_report = render_ci_pr_gate_markdown(
    traces.len(),
    agree.accuracy,
    agree.cohens_kappa,
    agree.pabak,
    l3b_escalation_rate,
    cache_hits,
    &tier_counts,
  );

  Ok(CascadeAuditSummary {
    total_cases: traces.len(),
    cache_hits,
    cache_misses,
    tier_counts,
    accuracy: agree.accuracy,
    cohens_kappa: agree.cohens_kappa,
    pabak: agree.pabak,
    l3b_escalation_rate,
    all_expected_tiers_matched: all_matched,
    markdown_pr_report,
    traces,
  })
}

/// Render a GitHub Actions PR comment Markdown table summarizing the four-tier regression gate.
pub fn render_ci_pr_gate_markdown(
  total_cases: usize,
  accuracy: f64,
  kappa: f64,
  pabak: f64,
  l3b_rate: f64,
  cache_hits: usize,
  tier_counts: &HashMap<String, usize>,
) -> String {
  let badge = if kappa >= 0.80 { "PASS" } else { "BLOCK" };
  let l1 = tier_counts.get("L1_Deterministic").copied().unwrap_or(0);
  let l2 = tier_counts.get("L2_NliContradiction").copied().unwrap_or(0);
  let l3a = tier_counts.get("L3A_ConformalPass").copied().unwrap_or(0)
    + tier_counts.get("L3A_ConformalBlock").copied().unwrap_or(0);
  let l3b = tier_counts.get("L3B_HttpJudge").copied().unwrap_or(0);

  format!(
    "### `rie-eval v1.0.0` CI Regression Gate: **{badge}**\n\
     | Metric | Value | Threshold |\n\
     | :--- | :---: | :---: |\n\
     | Cases Audited | `{total_cases}` (`{cache_hits}` cache hits) | — |\n\
     | Agreement Accuracy | `{:.2}%` | `>= 90.00%` |\n\
     | **Cohen's kappa** | **`{kappa:.4}`** | **`>= 0.8000`** |\n\
     | **PABAK** | `{pabak:.4}` | `>= 0.8000` |\n\
     | Tier Exit Split (`L1 / L2 / L3A / L3B`) | `{l1} / {l2} / {l3a} / {l3b}` | L3B `{:.1}%` |\n",
    accuracy * 100.0,
    l3b_rate * 100.0,
  )
}
