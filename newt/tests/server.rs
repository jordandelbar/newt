#![cfg(all(any(feature = "ort-cpu", feature = "tract"), not(feature = "ort-cuda")))]

mod common;

use common::{CLASSES, FEATURES, http, infer_body, onnx_repo, start};
use newt::proto::{
    ModelInferRequest, ModelMetadataRequest,
    grpc_inference_service_client::GrpcInferenceServiceClient,
    model_infer_request::InferInputTensor,
};
use rstest::rstest;
use serde_json::json;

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

#[rstest]
#[case::image_classifier("image_classifier", "image", "logits")]
#[case::mobilenet("mobilenet", "input", "output")]
#[tokio::test(flavor = "multi_thread")]
async fn http_metadata_comes_from_the_onnx_file(
    #[case] model: &str,
    #[case] input: &str,
    #[case] output: &str,
) {
    let server = start(onnx_repo(&format!("http_metadata_{model}"), false), true)
        .await
        .unwrap();

    let (status, body) = http(&server, "GET", &format!("/v2/models/{model}"), "").await;

    assert_eq!(status, 200, "{body}");
    let metadata: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(metadata["inputs"][0]["name"], input);
    assert_eq!(metadata["inputs"][0]["shape"], json!([-1, FEATURES]));
    assert_eq!(metadata["outputs"][0]["name"], output);
    assert_eq!(metadata["outputs"][0]["shape"], json!([-1, CLASSES]));
    server.shutdown().await;
}

#[rstest]
#[case::image_classifier("image_classifier", "image", "logits")]
#[case::mobilenet("mobilenet", "input", "output")]
#[tokio::test(flavor = "multi_thread")]
async fn http_infer_computes_with_the_loaded_model(
    #[case] model: &str,
    #[case] input: &str,
    #[case] output: &str,
) {
    let server = start(onnx_repo(&format!("http_infer_{model}"), false), true)
        .await
        .unwrap();

    let (status, body) = http(
        &server,
        "POST",
        &format!("/v2/models/{model}/infer"),
        &infer_body(input),
    )
    .await;

    assert_eq!(status, 200, "{body}");
    let response: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(response["model_name"], model);
    assert_eq!(response["outputs"][0]["name"], output);
    assert_eq!(response["outputs"][0]["data"], json!([4.0, 6.0]));
    server.shutdown().await;
}

#[rstest]
#[case::image_classifier("image_classifier", "image", "logits")]
#[case::mobilenet("mobilenet", "input", "output")]
#[tokio::test(flavor = "multi_thread")]
async fn grpc_metadata_comes_from_the_onnx_file(
    #[case] model: &str,
    #[case] input: &str,
    #[case] output: &str,
) {
    let server = start(onnx_repo(&format!("grpc_metadata_{model}"), false), true)
        .await
        .unwrap();
    let mut client = GrpcInferenceServiceClient::connect(format!("http://{}", server.grpc_addr()))
        .await
        .unwrap();
    let request = ModelMetadataRequest {
        name: model.into(),
        version: String::new(),
    };

    let metadata = client.model_metadata(request).await.unwrap().into_inner();

    assert_eq!(metadata.inputs[0].name, input);
    assert_eq!(metadata.inputs[0].shape, vec![-1, FEATURES as i64]);
    assert_eq!(metadata.outputs[0].name, output);
    assert_eq!(metadata.outputs[0].shape, vec![-1, CLASSES as i64]);
    // Graceful shutdown waits for open connections to close.
    drop(client);
    server.shutdown().await;
}

#[rstest]
#[case::image_classifier("image_classifier", "image", "logits")]
#[case::mobilenet("mobilenet", "input", "output")]
#[tokio::test(flavor = "multi_thread")]
async fn grpc_infer_computes_with_the_loaded_model(
    #[case] model: &str,
    #[case] input: &str,
    #[case] output: &str,
) {
    let server = start(onnx_repo(&format!("grpc_infer_{model}"), false), true)
        .await
        .unwrap();
    let mut client = GrpcInferenceServiceClient::connect(format!("http://{}", server.grpc_addr()))
        .await
        .unwrap();
    let request = ModelInferRequest {
        model_name: model.into(),
        inputs: vec![InferInputTensor {
            name: input.into(),
            datatype: "FP32".into(),
            shape: vec![1, FEATURES as i64],
            ..Default::default()
        }],
        raw_input_contents: vec![
            [1.0f32, 2.0, 3.0, 4.0]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect(),
        ],
        ..Default::default()
    };

    let response = client.model_infer(request).await.unwrap().into_inner();

    assert_eq!(response.model_name, model);
    assert_eq!(response.outputs[0].name, output);
    let scores: Vec<f32> = response.raw_output_contents[0]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(scores, vec![4.0, 6.0]);
    // Graceful shutdown waits for open connections to close.
    drop(client);
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_broken_model_fails_startup_by_default() {
    let repo = onnx_repo("strict", true);

    let error = start(repo, true).await.err().expect("startup must fail");

    assert!(error.contains("failed to load"), "{error}");
}

#[tokio::test(flavor = "multi_thread")]
async fn degraded_mode_serves_the_healthy_model_and_explains_the_broken_one() {
    let server = start(onnx_repo("degraded", true), false).await.unwrap();

    let (status, body) = http(&server, "GET", "/v2/models/mobilenet", "").await;

    assert_eq!(status, 503);
    assert!(
        body.contains("failed to load"),
        "metadata should say why: {body}"
    );
    let healthy = http(
        &server,
        "POST",
        "/v2/models/image_classifier/infer",
        &infer_body("image"),
    )
    .await;
    assert_eq!(healthy.0, 200, "{}", healthy.1);
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn unloading_removes_the_model_and_the_other_keeps_serving() {
    let server = start(onnx_repo("unload", false), true).await.unwrap();

    let (status, body) = http(
        &server,
        "POST",
        "/v2/repository/models/mobilenet/unload",
        "",
    )
    .await;

    assert_eq!(status, 200, "{body}");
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
    let other = http(
        &server,
        "POST",
        "/v2/models/image_classifier/infer",
        &infer_body("image"),
    )
    .await;
    assert_eq!(other.0, 200, "{}", other.1);
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn unloading_twice_is_400() {
    let server = start(onnx_repo("unload_twice", false), true).await.unwrap();
    let first = http(
        &server,
        "POST",
        "/v2/repository/models/mobilenet/unload",
        "",
    )
    .await;
    assert_eq!(first.0, 200, "{}", first.1);

    let (status, body) = http(
        &server,
        "POST",
        "/v2/repository/models/mobilenet/unload",
        "",
    )
    .await;

    assert_eq!(status, 400, "{body}");
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn loading_brings_an_unloaded_model_back() {
    let server = start(onnx_repo("reload", false), true).await.unwrap();
    let unload = http(
        &server,
        "POST",
        "/v2/repository/models/mobilenet/unload",
        "",
    )
    .await;
    assert_eq!(unload.0, 200, "{}", unload.1);

    let (status, body) = http(&server, "POST", "/v2/repository/models/mobilenet/load", "").await;

    assert_eq!(status, 200, "{body}");
    assert_eq!(
        http(&server, "GET", "/v2/models/mobilenet/ready", "")
            .await
            .0,
        200
    );
    let infer = http(
        &server,
        "POST",
        "/v2/models/mobilenet/infer",
        &infer_body("input"),
    )
    .await;
    assert_eq!(infer.0, 200, "{}", infer.1);
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn loading_an_unknown_model_is_400() {
    let server = start(onnx_repo("load_unknown", false), true).await.unwrap();

    let (status, body) = http(&server, "POST", "/v2/repository/models/nope/load", "").await;

    assert_eq!(status, 400, "{body}");
    server.shutdown().await;
}

/// Scenario: two clients keep calling mobilenet while it is reloaded three
/// times. Each reload puts the new version in place first, then waits for the
/// old pipeline to finish the jobs it already accepted, so every request
/// should get a 200.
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
                    let (status, _) = http(
                        &server,
                        "POST",
                        "/v2/models/mobilenet/infer",
                        &infer_body("input"),
                    )
                    .await;
                    statuses.push(status);
                }
                statuses
            })
        })
        .collect();

    let reloads = [
        http(&server, "POST", "/v2/repository/models/mobilenet/load", "")
            .await
            .0,
        http(&server, "POST", "/v2/repository/models/mobilenet/load", "")
            .await
            .0,
        http(&server, "POST", "/v2/repository/models/mobilenet/load", "")
            .await
            .0,
    ];
    stop.store(true, std::sync::atomic::Ordering::Relaxed);

    assert_eq!(reloads, [200, 200, 200]);
    for client in clients {
        let statuses = client.await.unwrap();
        assert!(
            !statuses.is_empty(),
            "a client sent nothing during the swap"
        );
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

/// Scenario: after the first load, mobilenet's file on disk is replaced with
/// garbage. A reload reads the file again and fails. The version already in
/// memory keeps serving and the index still reports it as READY.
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
    let infer = http(
        &server,
        "POST",
        "/v2/models/mobilenet/infer",
        &infer_body("input"),
    )
    .await;
    assert_eq!(
        infer.0, 200,
        "the old version must keep serving: {}",
        infer.1
    );
    let (_, index) = http(&server, "POST", "/v2/repository/index", "").await;
    assert_eq!(index_state(&index, "mobilenet").0, "READY");
    server.shutdown().await;
}
