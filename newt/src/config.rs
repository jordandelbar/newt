use std::net::SocketAddr;

use crate::Repository;

pub struct Config {
    pub repository: Repository,
    pub http_addr: SocketAddr,
    pub grpc_addr: SocketAddr,
    pub exit_on_error: bool,
    pub exit_timeout: std::time::Duration,
    pub grpc_max_request_bytes: usize,
    pub http_max_request_bytes: usize,
}

impl Config {
    pub fn from_env() -> Self {
        let var =
            |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.to_string());
        Self {
            repository: Repository::new(var("MODEL_REPOSITORY", "model_repository")),
            http_addr: var("HTTP_ADDR", "127.0.0.1:3000")
                .parse()
                .expect("HTTP_ADDR must be host:port"),
            grpc_addr: var("GRPC_ADDR", "127.0.0.1:8001")
                .parse()
                .expect("GRPC_ADDR must be host:port"),
            exit_on_error: var("EXIT_ON_ERROR", "true") != "false",
            exit_timeout: std::time::Duration::from_secs(
                var("EXIT_TIMEOUT_SECS", "25")
                    .parse()
                    .expect("EXIT_TIMEOUT_SECS must be a whole number of seconds"),
            ),
            grpc_max_request_bytes: var("GRPC_MAX_REQUEST_BYTES", "16777216") // 16 MiB
                .parse()
                .expect("GRPC_MAX_REQUEST_BYTES must be a positive number"),
            http_max_request_bytes: var("HTTP_MAX_REQUEST_BYTES", "16777216") // 16 MiB
                .parse()
                .expect("HTTP_MAX_REQUEST_BYTES must be a positive number"),
        }
    }
}
