use rie_eval::BoxResult;
use rie_eval::golden::{resolve_default_fixture_path, run_full_verification};

#[tokio::main]
async fn main() -> BoxResult<()> {
  let _ = tracing_subscriber::fmt()
    .with_env_filter(
      tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
    )
    .try_init();

  let fixture_path = resolve_default_fixture_path();
  let report = run_full_verification(&fixture_path).await?;
  println!("{}", serde_json::to_string_pretty(&report)?);
  Ok(())
}
