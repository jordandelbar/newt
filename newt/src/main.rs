use newt::{Config, Server};

#[tokio::main]
async fn main() {
    let server = Server::start(Config::from_env())
        .await
        .unwrap_or_else(|error| {
            eprintln!("{error}");
            std::process::exit(1);
        });
    let _ = tokio::signal::ctrl_c().await;
    server.shutdown().await
}
