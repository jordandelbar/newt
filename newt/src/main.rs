use newt::{Config, Server};
use tokio::signal::unix::{SignalKind, signal};

fn main() {
    init_logging();

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    cap_malloc_arenas();

    tokio::runtime::Runtime::new()
        .expect("failed to start the tokio runtime")
        .block_on(serve());
}

async fn serve() {
    let config = Config::from_env();
    let exit_timeout = config.exit_timeout;
    let server = Server::start(config).await.unwrap_or_else(|error| {
        tracing::error!(%error, "failed to start");
        std::process::exit(1);
    });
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
        std::process::exit(1);
    }
    tracing::info!("shutdown complete");
}

fn init_logging() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let logs = tracing_subscriber::fmt().with_env_filter(filter);
    if std::env::var("LOG_FORMAT").is_ok_and(|format| format == "json") {
        logs.json().init();
    } else {
        logs.init();
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn cap_malloc_arenas() {
    if std::env::var_os("MALLOC_ARENA_MAX").is_some() {
        return;
    }
    // SAFETY: mallopt only changes allocator parameters; it takes no pointers.
    if unsafe { libc::mallopt(libc::M_ARENA_MAX, 2) } == 0 {
        tracing::warn!("mallopt(M_ARENA_MAX) failed, keeping the glibc default");
    }
}
