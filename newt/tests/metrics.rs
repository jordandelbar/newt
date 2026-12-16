#![cfg(all(any(feature = "ort-cpu", feature = "tract"), not(feature = "ort-cuda")))]

mod common;

use common::{FEATURES, http, infer_body, le_bytes, onnx_repo};
use newt::{
    Server,
    proto::{
        ModelInferRequest, ModelMetadataRequest, ServerLiveRequest,
        grpc_inference_service_client::GrpcInferenceServiceClient,
        model_infer_request::InferInputTensor,
    },
};
use rstest::rstest;
use tokio::sync::Mutex;

// The metrics registry is global to the process: tests that read counters
// take turns so they never see each other's requests.
static LOCK: Mutex<()> = Mutex::const_new(());

async fn start() -> Server {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let name = format!(
        "metrics_{}",
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    );
    common::start(onnx_repo(&name, false), true).await.unwrap()
}

async fn scrape(server: &Server) -> String {
    let (status, body) = http(server, "GET", "/metrics", "").await;
    assert_eq!(status, 200);
    body
}

/// A series that was never encoded counts as 0.
fn value(text: &str, series: &str) -> f64 {
    text.lines()
        .find_map(|line| line.strip_prefix(series)?.strip_prefix(' '))
        .map(|rest| rest.split_whitespace().next().unwrap().parse().unwrap())
        .unwrap_or(0.0)
}

fn delta(before: &str, after: &str, series: &str) -> f64 {
    value(after, series) - value(before, series)
}

#[tokio::test(flavor = "multi_thread")]
async fn metrics_endpoint_serves_prometheus_text() {
    let _guard = LOCK.lock().await;
    let server = start().await;
    // Send one request first: labelled families (requests, skipped_requests) only appear once
    // they have a label set.
    let infer = http(
        &server,
        "POST",
        "/v2/models/mobilenet/infer",
        &infer_body("input"),
    )
    .await;
    assert_eq!(infer.0, 200, "{}", infer.1);

    let text = scrape(&server).await;

    let missing: Vec<&str> = [
        "requests",
        "queue_duration_seconds",
        "compute_duration_seconds",
        "batch_size",
    ]
    .into_iter()
    .filter(|family| !text.contains(&format!("# TYPE {family}")))
    .collect();
    assert_eq!(missing, Vec::<&str>::new(), "{text}");
    server.shutdown().await;
}

#[rstest]
#[case::ok("/v2/models/mobilenet/infer", infer_body("input"), 200)]
#[case::malformed("/v2/models/mobilenet/infer", r#"{"inputs":[]}"#.to_string(), 400)]
#[case::unknown_model("/v2/models/nope/infer", infer_body("input"), 404)]
#[case::versioned("/v2/models/mobilenet/versions/1/infer", infer_body("input"), 200)]
#[case::other_version("/v2/models/mobilenet/versions/2/infer", infer_body("input"), 404)]
#[tokio::test(flavor = "multi_thread")]
async fn each_infer_status_is_counted_once(
    #[case] path: &str,
    #[case] body: String,
    #[case] expected: u16,
) {
    let _guard = LOCK.lock().await;
    let server = start().await;
    let before = scrape(&server).await;

    let (status, _) = http(&server, "POST", path, &body).await;

    let after = scrape(&server).await;
    assert_eq!(status, expected);
    for code in [200, 400, 404] {
        let counted = delta(&before, &after, &requests_total(&code.to_string(), "http"));
        let wanted = if code == expected { 1.0 } else { 0.0 };
        assert_eq!(counted, wanted, "requests_total for {code}");
    }
    for code in ["0", "5"] {
        let counted = delta(&before, &after, &requests_total(code, "grpc"));
        assert_eq!(counted, 0.0, "an http request counted as grpc {code}");
    }
    server.shutdown().await;
}

fn requests_total(code: &str, protocol: &str) -> String {
    format!("requests_total{{code=\"{code}\",protocol=\"{protocol}\"}}")
}

#[derive(Clone, Copy, Debug)]
enum GrpcCall {
    Infer(&'static str),
    ServerLive,
    UnknownModelMetadata,
}

fn infer_request(model: &str) -> ModelInferRequest {
    ModelInferRequest {
        model_name: model.into(),
        inputs: vec![InferInputTensor {
            name: "input".into(),
            datatype: "FP32".into(),
            shape: vec![1, FEATURES as i64],
            ..Default::default()
        }],
        raw_input_contents: vec![le_bytes(&[1.0, 2.0, 3.0, 4.0]).into()],
        ..Default::default()
    }
}

/// Only inference is counted, as on http: `None` means the call adds to no series.
#[rstest]
#[case::ok(GrpcCall::Infer("mobilenet"), 0, Some("0"))]
#[case::unknown_model(GrpcCall::Infer("nope"), 5, Some("5"))]
#[case::not_inference(GrpcCall::ServerLive, 0, None)]
#[case::not_inference_error(GrpcCall::UnknownModelMetadata, 5, None)]
#[tokio::test(flavor = "multi_thread")]
async fn each_grpc_infer_status_is_counted_once(
    #[case] call: GrpcCall,
    #[case] status: i32,
    #[case] counted_as: Option<&str>,
) {
    let _guard = LOCK.lock().await;
    let server = start().await;
    let mut client = GrpcInferenceServiceClient::connect(format!("http://{}", server.grpc_addr()))
        .await
        .unwrap();
    let before = scrape(&server).await;

    let outcome = match call {
        GrpcCall::Infer(model) => client.model_infer(infer_request(model)).await.map(|_| ()),
        GrpcCall::ServerLive => client.server_live(ServerLiveRequest {}).await.map(|_| ()),
        GrpcCall::UnknownModelMetadata => client
            .model_metadata(ModelMetadataRequest {
                name: "nope".into(),
                version: String::new(),
            })
            .await
            .map(|_| ()),
    };

    let after = scrape(&server).await;
    let code = outcome.map_or_else(|status| i32::from(status.code()), |()| 0);
    assert_eq!(code, status, "{call:?}");
    for code in ["0", "5"] {
        let counted = delta(&before, &after, &requests_total(code, "grpc"));
        let wanted = if Some(code) == counted_as { 1.0 } else { 0.0 };
        assert_eq!(counted, wanted, "requests_total for grpc {code}");
    }
    for code in [200, 404] {
        let counted = delta(&before, &after, &requests_total(&code.to_string(), "http"));
        assert_eq!(counted, 0.0, "a grpc call counted as http {code}");
    }
    // Drop the client first: graceful shutdown waits for open connections.
    drop(client);
    server.shutdown().await;
}

/// The batcher may group the six requests any way, so the assertions rely only on
/// totals: each job is queued once and lands in exactly one batch.
#[tokio::test(flavor = "multi_thread")]
async fn real_traffic_feeds_queue_compute_and_batch_histograms() {
    let _guard = LOCK.lock().await;
    let server = std::sync::Arc::new(start().await);
    let before = scrape(&server).await;

    let requests: Vec<_> = (0..6)
        .map(|_| {
            let server = server.clone();
            tokio::spawn(async move {
                http(
                    &server,
                    "POST",
                    "/v2/models/mobilenet/infer",
                    &infer_body("input"),
                )
                .await
                .0
            })
        })
        .collect();
    let mut statuses = Vec::new();
    for request in requests {
        statuses.push(request.await.unwrap());
    }

    let after = scrape(&server).await;
    assert_eq!(statuses, [200; 6]);
    assert_eq!(delta(&before, &after, "queue_duration_seconds_count"), 6.0);
    assert_eq!(delta(&before, &after, "batch_size_sum"), 6.0);
    let batches = delta(&before, &after, "compute_duration_seconds_count");
    assert!(
        (1.0..=6.0).contains(&batches),
        "{batches} batches for 6 jobs"
    );
    assert_eq!(
        delta(&before, &after, "batch_size_count"),
        batches,
        "one batch_size per computed batch"
    );
    let compute = delta(&before, &after, "compute_duration_seconds_sum");
    assert!(
        compute > 0.0 && compute < 6.0,
        "compute sum {compute}: is it in seconds?"
    );
    let queued = delta(&before, &after, "queue_duration_seconds_sum");
    assert!(queued < 6.0, "queue sum {queued}: is it in seconds?");
    std::sync::Arc::into_inner(server)
        .expect("requests still hold the server")
        .shutdown()
        .await;
}
