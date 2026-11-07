#![cfg(all(any(feature = "ort-cpu", feature = "tract"), not(feature = "ort-cuda")))]

use newt::proto::{
    ModelInferRequest, ModelMetadataRequest,
    grpc_inference_service_client::GrpcInferenceServiceClient,
    model_infer_request::InferInputTensor,
};
use newt::{Config, Repository, Server};
use std::path::{Path, PathBuf};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const REPO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../model_repository");
const IMAGE: usize = 3 * 224 * 224;

async fn start(repository: impl Into<PathBuf>, exit_on_error: bool) -> Result<Server, String> {
    Server::start(Config {
        repository: Repository::new(repository),
        http_addr: "127.0.0.1:0".parse().unwrap(),
        grpc_addr: "127.0.0.1:0".parse().unwrap(),
        exit_on_error,
    })
    .await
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
    let status = raw[9..12].parse().unwrap();
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (status, body)
}

fn infer_body(input: &str) -> String {
    let data = vec!["0"; IMAGE].join(",");
    format!(
        r#"{{"inputs":[{{"name":"{input}","shape":[1,3,224,224],"datatype":"FP32","data":[{data}]}}]}}"#
    )
}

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

#[tokio::test(flavor = "multi_thread")]
async fn both_models_serve_over_http() {
    let server = start(onnx_repo("http", false), true).await.unwrap();
    assert_eq!(http(&server, "GET", "/v2/health/ready", "").await.0, 200);
    for (model, input, output) in [
        ("image_classifier", "image", "logits"),
        ("mobilenet", "input", "output"),
    ] {
        let (status, body) = http(&server, "GET", &format!("/v2/models/{model}"), "").await;
        assert_eq!(status, 200, "{body}");
        assert!(
            body.contains(&format!(r#""name":"{input}""#)),
            "{model} metadata: {body}"
        );

        let (status, body) = http(
            &server,
            "POST",
            &format!("/v2/models/{model}/infer"),
            &infer_body(input),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(json["model_name"], model);
        assert_eq!(json["outputs"][0]["name"], output);
        assert_eq!(json["outputs"][0]["data"].as_array().unwrap().len(), 1000);
    }
    let (status, body) = http(&server, "GET", "/v2/models/nope/ready", "").await;
    assert_eq!(status, 404, "{body}");
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn both_models_serve_over_grpc() {
    let server = start(onnx_repo("grpc", false), true).await.unwrap();
    let mut client = GrpcInferenceServiceClient::connect(format!("http://{}", server.grpc_addr()))
        .await
        .unwrap();
    for (model, input) in [("image_classifier", "image"), ("mobilenet", "input")] {
        let meta = client
            .model_metadata(ModelMetadataRequest {
                name: model.into(),
                version: String::new(),
            })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(meta.inputs[0].name, input);

        let request = ModelInferRequest {
            model_name: model.into(),
            inputs: vec![InferInputTensor {
                name: input.into(),
                datatype: "FP32".into(),
                shape: vec![1, 3, 224, 224],
                ..Default::default()
            }],
            raw_input_contents: vec![vec![0u8; IMAGE * 4]],
            ..Default::default()
        };
        let response = client.model_infer(request).await.unwrap().into_inner();
        assert_eq!(response.model_name, model);
        assert_eq!(response.raw_output_contents[0].len(), 1000 * 4);
    }
    let missing = client
        .model_metadata(ModelMetadataRequest {
            name: "nope".into(),
            version: String::new(),
        })
        .await
        .unwrap_err();
    assert_eq!(missing.code(), tonic::Code::NotFound);
    drop(client);
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_broken_model_fails_startup_by_default() {
    let err = start(onnx_repo("strict", true), true)
        .await
        .err()
        .expect("startup must fail");
    assert!(err.contains("failed to load"), "{err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn degraded_mode_serves_the_healthy_model_and_explains_the_broken_one() {
    let server = start(onnx_repo("degraded", true), false).await.unwrap();
    let mut ready = 0;
    for _ in 0..50 {
        ready = http(&server, "GET", "/v2/health/ready", "").await.0;
        if ready == 200 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert_eq!(
        ready, 200,
        "a settled failure must not keep the server unready"
    );
    assert_eq!(
        http(&server, "GET", "/v2/models/image_classifier/ready", "")
            .await
            .0,
        200
    );
    assert_eq!(
        http(&server, "GET", "/v2/models/mobilenet/ready", "")
            .await
            .0,
        503
    );
    let (status, body) = http(&server, "GET", "/v2/models/mobilenet", "").await;
    assert_eq!(status, 503);
    assert!(
        body.contains("failed to load"),
        "metadata should say why: {body}"
    );
    server.shutdown().await;
}

fn index_state(index: &str, model: &str) -> (String, String) {
    let entries: Vec<serde_json::Value> = serde_json::from_str(index).unwrap();
    let entry = entries
        .iter()
        .find(|e| e["name"] == model)
        .unwrap_or_else(|| panic!("{model} not in {index}"));
    (
        entry["state"].as_str().unwrap().to_string(),
        entry["reason"].as_str().unwrap().to_string(),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn unload_then_load_while_the_other_model_keeps_serving() {
    let server = start(onnx_repo("unload_load", false), true).await.unwrap();
    let (status, index) = http(&server, "POST", "/v2/repository/index", "").await;
    assert_eq!(status, 200, "{index}");
    assert_eq!(index_state(&index, "mobilenet").0, "READY");
    assert_eq!(index_state(&index, "image_classifier").0, "READY");

    assert_eq!(
        http(
            &server,
            "POST",
            "/v2/repository/models/mobilenet/unload",
            ""
        )
        .await
        .0,
        200
    );
    assert_eq!(
        http(&server, "GET", "/v2/models/mobilenet/ready", "")
            .await
            .0,
        404
    );
    let (_, index) = http(&server, "POST", "/v2/repository/index", "").await;
    assert_eq!(
        index_state(&index, "mobilenet"),
        ("UNAVAILABLE".to_string(), "unloaded".to_string())
    );
    let (status, _) = http(
        &server,
        "POST",
        "/v2/models/image_classifier/infer",
        &infer_body("image"),
    )
    .await;
    assert_eq!(status, 200, "the other model must keep serving");
    assert_eq!(
        http(
            &server,
            "POST",
            "/v2/repository/models/mobilenet/unload",
            ""
        )
        .await
        .0,
        400,
        "already unloaded"
    );

    assert_eq!(
        http(&server, "POST", "/v2/repository/models/mobilenet/load", "")
            .await
            .0,
        200
    );
    assert_eq!(
        http(&server, "GET", "/v2/models/mobilenet/ready", "")
            .await
            .0,
        200
    );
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
        http(&server, "POST", "/v2/repository/models/nope/load", "")
            .await
            .0,
        400
    );
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn hot_swap_drops_no_request() {
    let server = std::sync::Arc::new(start(onnx_repo("hot_swap", false), true).await.unwrap());
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let clients: Vec<_> = (0..2)
        .map(|_| {
            let (server, stop) = (server.clone(), stop.clone());
            tokio::spawn(async move {
                let mut statuses = Vec::new();
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    statuses.push(
                        http(
                            &server,
                            "POST",
                            "/v2/models/mobilenet/infer",
                            &infer_body("input"),
                        )
                        .await
                        .0,
                    );
                }
                statuses
            })
        })
        .collect();
    for _ in 0..3 {
        assert_eq!(
            http(&server, "POST", "/v2/repository/models/mobilenet/load", "")
                .await
                .0,
            200
        );
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for client in clients {
        let statuses = client.await.unwrap();
        assert!(!statuses.is_empty());
        assert!(
            statuses.iter().all(|&s| s == 200),
            "a request failed during the swap: {statuses:?}"
        );
    }
    std::sync::Arc::into_inner(server)
        .expect("clients still hold the server")
        .shutdown()
        .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_reload_keeps_the_old_version_serving() {
    let repo = onnx_repo("failed_reload", false);
    let server = start(&repo, true).await.unwrap();
    let onnx = repo.join("mobilenet/1/model.onnx");
    std::fs::remove_file(&onnx).unwrap();
    std::fs::write(&onnx, b"not an onnx model").unwrap();

    let (status, body) = http(&server, "POST", "/v2/repository/models/mobilenet/load", "").await;
    assert_eq!(status, 400, "{body}");
    assert!(body.contains("error"), "{body}");
    assert_eq!(
        http(
            &server,
            "POST",
            "/v2/models/mobilenet/infer",
            &infer_body("input")
        )
        .await
        .0,
        200,
        "the old version must keep serving after a failed reload"
    );
    let (_, index) = http(&server, "POST", "/v2/repository/index", "").await;
    assert_eq!(index_state(&index, "mobilenet").0, "READY");
    server.shutdown().await;
}
