#![cfg(all(any(feature = "ort-cpu", feature = "tract"), not(feature = "ort-cuda")))]

use newt::{Config, Repository, Server};
use std::path::{Path, PathBuf};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Mutex;

static LOCK: Mutex<()> = Mutex::const_new(());
const REPO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../model_repository");

async fn start() -> Server {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let name = format!(
        "metrics_{}",
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    );
    Server::start(Config {
        repository: Repository::new(onnx_repo(&name, false)),
        http_addr: "127.0.0.1:0".parse().unwrap(),
        grpc_addr: "127.0.0.1:0".parse().unwrap(),
        exit_on_error: true,
    })
    .await
    .unwrap()
}

/// A repository in a temp dir with both real ONNX models, served by whatever
/// ONNX backend is compiled in (ORT on CPU, or tract). `broken` replaces
/// mobilenet's model with garbage so that it fails to load.
fn onnx_repo(name: &str, broken: bool) -> PathBuf {
    let repo = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("onnx_repos")
        .join(name);
    let _ = std::fs::remove_dir_all(&repo);
    for model in ["image_classifier", "mobilenet"] {
        let version = repo.join(model).join("1");
        std::fs::create_dir_all(&version).unwrap();
        std::fs::write(
            repo.join(model).join("config.pbtxt"),
            "platform: \"onnxruntime_onnx\"\nmax_batch_size: 8\ndynamic_batching { max_queue_delay_microseconds: 2000 }\n",
        )
        .unwrap();
        let onnx = version.join("model.onnx");
        if broken && model == "mobilenet" {
            std::fs::write(&onnx, b"not an onnx model").unwrap();
        } else {
            std::os::unix::fs::symlink(Path::new(REPO).join(model).join("1/model.onnx"), &onnx)
                .unwrap();
        }
    }
    repo
}

async fn http(server: &Server, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut stream = tokio::net::TcpStream::connect(server.http_addr())
        .await
        .unwrap();
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).await.unwrap();
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (raw[9..12].parse().unwrap(), body)
}

async fn scrape(server: &Server) -> String {
    let (status, body) = http(server, "GET", "/metrics", "").await;
    assert_eq!(status, 200);
    body
}

// Value of one exact series, e.g. `batch_size_count` or `requests_total{code="400"}`.
// Missing series count as 0.
fn value(text: &str, series: &str) -> f64 {
    text.lines()
        .find_map(|line| line.strip_prefix(series)?.strip_prefix(' '))
        .map(|rest| rest.split_whitespace().next().unwrap().parse().unwrap())
        .unwrap_or(0.0)
}

fn delta(before: &str, after: &str, series: &str) -> f64 {
    value(after, series) - value(before, series)
}

fn infer_body(input: &str) -> String {
    let data = vec!["0"; 3 * 224 * 224].join(",");
    format!(
        r#"{{"inputs":[{{"name":"{input}","shape":[1,3,224,224],"datatype":"FP32","data":[{data}]}}]}}"#
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn metrics_endpoint_serves_prometheus_text() {
    let _guard = LOCK.lock().await;
    let server = start().await;
    // Labelled families (requests, skipped_jobs) are only encoded once a label set exists.
    assert_eq!(
        http(
            &server,
            "POST",
            "/v2/models/mobilenet/infer",
            &infer_body("input")
        )
        .await
        .0,
        200
    );
    let text = scrape(&server).await;
    for family in [
        "requests",
        "queue_duration_seconds",
        "compute_duration_seconds",
        "batch_size",
    ] {
        assert!(
            text.contains(&format!("# TYPE {family}")),
            "missing {family}:\n{text}"
        );
    }
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn every_infer_status_is_counted_once() {
    let _guard = LOCK.lock().await;
    let server = start().await;
    let before = scrape(&server).await;
    assert_eq!(
        http(
            &server,
            "POST",
            "/v2/models/mobilenet/infer",
            &infer_body("input")
        )
        .await
        .0,
        200
    );
    assert_eq!(
        http(
            &server,
            "POST",
            "/v2/models/mobilenet/infer",
            r#"{"inputs":[]}"#
        )
        .await
        .0,
        400
    );
    assert_eq!(
        http(
            &server,
            "POST",
            "/v2/models/nope/infer",
            &infer_body("input")
        )
        .await
        .0,
        404
    );
    let after = scrape(&server).await;
    for code in ["200", "400", "404"] {
        assert_eq!(
            delta(
                &before,
                &after,
                &format!("requests_total{{code=\"{code}\"}}")
            ),
            1.0,
            "code {code}"
        );
    }
    server.shutdown().await;
}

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
    for request in requests {
        assert_eq!(request.await.unwrap(), 200);
    }
    let after = scrape(&server).await;
    // Every job is queued once and lands in exactly one batch; how they were
    // grouped depends on real timing, so batch and compute counts get a range.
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
