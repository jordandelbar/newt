mod backend;
mod config;
mod engine;
mod http;
mod metrics;
mod model;
#[cfg(any(feature = "ort", feature = "tract"))]
mod onnx;
mod protocol;
mod registry;
mod repository;
mod server;
mod tensor;

mod grpc;

pub use config::Config;
pub use grpc::proto;
pub use repository::Repository;
pub use server::Server;

pub(crate) const SERVER_NAME: &str = env!("CARGO_PKG_NAME");
pub(crate) const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
pub(crate) const EXTENSIONS: &[&str] = &["binary_tensor_data"];

#[derive(Clone)]
pub(crate) struct AppState {
    pub(crate) models: std::sync::Arc<registry::Models>,
}

#[cfg(test)]
impl AppState {
    pub(crate) fn with(models: Vec<model::Model>) -> Self {
        Self {
            models: std::sync::Arc::new(registry::Models::with_running(models)),
        }
    }
}
