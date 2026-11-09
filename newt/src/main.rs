use newt::{Config, Server};

fn main() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    cap_malloc_arenas();

    tokio::runtime::Runtime::new()
        .expect("failed to start the tokio runtime")
        .block_on(serve());
}

async fn serve() {
    let server = Server::start(Config::from_env())
        .await
        .unwrap_or_else(|error| {
            eprintln!("{error}");
            std::process::exit(1);
        });
    let _ = tokio::signal::ctrl_c().await;
    server.shutdown().await
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn cap_malloc_arenas() {
    if std::env::var_os("MALLOC_ARENA_MAX").is_some() {
        return;
    }
    // SAFETY: mallopt only changes allocator parameters; it takes no pointers.
    if unsafe { libc::mallopt(libc::M_ARENA_MAX, 2) } == 0 {
        eprintln!("warning: mallopt(M_ARENA_MAX) failed, keeping the glibc default");
    }
}
