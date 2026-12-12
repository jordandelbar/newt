use std::sync::LazyLock;

use axum::{extract::Request, middleware::Next, response::Response};
use prometheus_client::{
    metrics::{
        counter::Counter,
        family::Family,
        histogram::{Histogram, exponential_buckets},
    },
    registry::Registry,
};

pub struct Metrics {
    pub registry: Registry,
    pub queue: Histogram,
    pub compute: Histogram,
    pub batch_size: Histogram,
    pub requests: Family<Vec<(String, String)>, Counter>,
    pub skipped_requests: Family<Vec<(String, String)>, Counter>,
}

pub static METRICS: LazyLock<Metrics> = LazyLock::new(|| {
    let mut registry = Registry::default();
    let queue = Histogram::new(exponential_buckets(0.001, 2.0, 10));
    let compute = Histogram::new(exponential_buckets(0.001, 2.0, 8));
    let batch_size = Histogram::new(exponential_buckets(1.0, 2.0, 6));
    let requests = Family::<Vec<(String, String)>, Counter>::default();
    let skipped_requests = Family::<Vec<(String, String)>, Counter>::default();
    registry.register(
        "queue_duration_seconds",
        "Time from admission to batch start",
        queue.clone(),
    );
    registry.register(
        "compute_duration_seconds",
        "Time from submitting a batch to collecting its outputs",
        compute.clone(),
    );
    registry.register(
        "batch_size",
        "Rows sent to one infer call",
        batch_size.clone(),
    );
    registry.register("requests", "HTTP requests by status code", requests.clone());
    registry.register(
        "skipped_requests",
        "Requests skipped because the client was already gone",
        skipped_requests.clone(),
    );
    Metrics {
        registry,
        queue,
        compute,
        batch_size,
        requests,
        skipped_requests,
    }
});

pub(crate) async fn count_requests(request: Request, next: Next) -> Response {
    let response = next.run(request).await;
    METRICS
        .requests
        .get_or_create(&vec![(
            "code".to_string(),
            response.status().as_u16().to_string(),
        )])
        .inc();
    response
}

pub(crate) async fn metrics() -> String {
    let mut body = String::new();
    prometheus_client::encoding::text::encode(&mut body, &METRICS.registry).unwrap();
    body
}
