use std::{
    future::Future,
    pin::Pin,
    sync::LazyLock,
    task::{Context, Poll},
};

use axum::{extract::Request, http, middleware::Next, response::Response};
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

#[derive(Clone)]
pub(crate) struct CountGrpc<S> {
    inner: S,
}

#[derive(Clone)]
pub(crate) struct CountGrpcLayer;

impl<S> tower::Layer<S> for CountGrpcLayer {
    type Service = CountGrpc<S>;

    fn layer(&self, inner: S) -> Self::Service {
        CountGrpc { inner }
    }
}

impl<S, B, ResBody> tower::Service<http::Request<B>> for CountGrpc<S>
where
    S: tower::Service<http::Request<B>, Response = http::Response<ResBody>>,
    S::Future: Send + 'static,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        let is_infer = request.uri().path() == "/inference.GRPCInferenceService/ModelInfer";
        let future = self.inner.call(request);
        Box::pin(async move {
            let response = future.await?;
            if is_infer {
                let code = response
                    .headers()
                    .get("grpc-status")
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or("0")
                    .to_string();
                METRICS
                    .requests
                    .get_or_create(&vec![
                        ("code".to_string(), code),
                        ("protocol".to_string(), "grpc".to_string()),
                    ])
                    .inc();
            }
            Ok(response)
        })
    }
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
    registry.register(
        "requests",
        "Inference requests by protocol and status code",
        requests.clone(),
    );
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
        .get_or_create(&vec![
            ("code".to_string(), response.status().as_u16().to_string()),
            ("protocol".to_string(), "http".to_string()),
        ])
        .inc();
    response
}

pub(crate) async fn metrics() -> String {
    let mut body = String::new();
    prometheus_client::encoding::text::encode(&mut body, &METRICS.registry).unwrap();
    body
}
