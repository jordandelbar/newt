use std::io::IsTerminal as _;

use newt::{Config, Server};
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_sdk::trace::SdkTracerProvider;
use tokio::signal::unix::{SignalKind, signal};
use tracing_subscriber::{layer::SubscriberExt as _, util::SubscriberInitExt as _};

const BANNER: &str = r"
  _  _            _
 | \| |_____ __ _| |_
 | .` / -_) V  V /  _|
 |_|\_\___|\_/\_/ \__|
";

fn main() {
    if std::io::stderr().is_terminal() {
        eprintln!("{BANNER}");
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let arenas_capped = cap_malloc_arenas();

    let runtime = tokio::runtime::Runtime::new().expect("failed to start the tokio runtime");
    let traces = runtime.block_on(async { init_logging() });

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if !arenas_capped {
        tracing::warn!("mallopt(M_ARENA_MAX) failed, keeping the glibc default");
    }

    let code = runtime.block_on(serve());
    if let Some(traces) = traces
        && let Err(error) = traces.shutdown()
    {
        tracing::warn!(%error, "could not flush traces");
    }
    std::process::exit(code);
}

async fn serve() -> i32 {
    let config = Config::from_env();
    let exit_timeout = config.exit_timeout;
    let server = match Server::start(config).await {
        Ok(server) => server,
        Err(error) => {
            tracing::error!(%error, "failed to start");
            return 1;
        }
    };
    let mut term = signal(SignalKind::terminate()).expect("failed to install the SIGTERM handler");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term.recv() => {}
    }
    tracing::info!("shutting down");
    if tokio::time::timeout(exit_timeout, server.shutdown())
        .await
        .is_err()
    {
        tracing::error!(?exit_timeout, "shutdown did not finish in time, exiting");
        return 1;
    }
    tracing::info!("shutdown complete");
    0
}

fn init_logging() -> Option<SdkTracerProvider> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let logs = tracing_subscriber::fmt::layer();
    let logs = if std::env::var("LOG_FORMAT").is_ok_and(|format| format == "json") {
        tracing_subscriber::Layer::boxed(logs.json())
    } else {
        tracing_subscriber::Layer::boxed(logs)
    };

    let traces = std::env::var_os("OTEL_EXPORTER_OTLP_ENDPOINT").map(|_| {
        let exporter = opentelemetry_otlp::SpanExporter::builder()
            .with_tonic()
            .build()
            .expect("failed to build the OTLP exporter");
        let service = std::env::var("OTEL_SERVICE_NAME").unwrap_or_else(|_| "newt".to_string());
        SdkTracerProvider::builder()
            .with_batch_exporter(exporter)
            .with_resource(
                opentelemetry_sdk::Resource::builder()
                    .with_service_name(service)
                    .build(),
            )
            .build()
    });
    let otel = traces
        .as_ref()
        .map(|traces| tracing_opentelemetry::layer().with_tracer(traces.tracer("newt")));

    tracing_subscriber::registry()
        .with(filter)
        .with(logs)
        .with(otel)
        .init();
    traces
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn cap_malloc_arenas() -> bool {
    if std::env::var_os("MALLOC_ARENA_MAX").is_some() {
        return true;
    }
    // SAFETY: mallopt only changes allocator parameters; it takes no pointers.
    unsafe { libc::mallopt(libc::M_ARENA_MAX, 4) != 0 }
}
