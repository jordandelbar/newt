mod backend;
mod config;
mod engine;
mod kserve;
mod metrics;
mod model;
mod models;
#[cfg(any(feature = "ort", feature = "tract"))]
mod onnx;
mod repository;
mod server;
#[cfg(test)]
mod test_support;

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
    pub(crate) models: std::sync::Arc<models::Models>,
}

#[cfg(test)]
impl AppState {
    pub(crate) fn with(models: Vec<model::Model>) -> Self {
        Self {
            models: std::sync::Arc::new(models::Models::with_running(models)),
        }
    }
}

pub(crate) fn app(state: AppState) -> axum::Router {
    use axum::routing::{get, post};
    axum::Router::new()
        .route("/v2/models/{name}/infer", post(kserve::model_infer))
        .layer(axum::middleware::from_fn(metrics::count_requests))
        .route("/metrics", get(metrics::metrics))
        .route("/v2", get(kserve::server_metadata))
        .route("/v2/health/live", get(kserve::live))
        .route("/v2/health/ready", get(kserve::ready))
        .route("/v2/models/{name}", get(kserve::model_metadata))
        .route("/v2/models/{name}/ready", get(kserve::model_ready))
        .route("/v2/repository/index", post(kserve::repository_index))
        .route(
            "/v2/repository/models/{name}/load",
            post(kserve::repository_load),
        )
        .route(
            "/v2/repository/models/{name}/unload",
            post(kserve::repository_unload),
        )
        .layer(axum::extract::DefaultBodyLimit::max(16 * 1024 * 1024)) // worst case ~25 chars per f32 x 150528 = 3.8 MB
        .with_state(state)
}
