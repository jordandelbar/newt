#![cfg(all(any(feature = "ort-cpu", feature = "tract"), not(feature = "ort-cuda")))]

mod common;

use common::{
    CLASSES, FEATURES, from_le_bytes, http, infer_body, le_bytes, model_dir, onnx_model, onnx_repo,
    start,
};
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
    // Drop the client first: graceful shutdown waits for open connections.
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
        raw_input_contents: vec![le_bytes(&[1.0, 2.0, 3.0, 4.0]).into()],
        ..Default::default()
    };

    let response = client.model_infer(request).await.unwrap().into_inner();

    assert_eq!(response.model_name, model);
    assert_eq!(response.outputs[0].name, output);
    assert_eq!(
        from_le_bytes(&response.raw_output_contents[0]),
        vec![4.0, 6.0]
    );
    // Drop the client first: graceful shutdown waits for open connections.
    drop(client);
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn grpc_rejects_requests_over_the_size_limit_and_keeps_serving() {
    let server = start(onnx_repo("grpc_size_limit", false), true)
        .await
        .unwrap();
    let mut client = GrpcInferenceServiceClient::connect(format!("http://{}", server.grpc_addr()))
        .await
        .unwrap();
    let request = |raw: Vec<u8>| ModelInferRequest {
        model_name: "image_classifier".into(),
        inputs: vec![InferInputTensor {
            name: "image".into(),
            datatype: "FP32".into(),
            shape: vec![1, FEATURES as i64],
            ..Default::default()
        }],
        raw_input_contents: vec![raw.into()],
        ..Default::default()
    };

    // The common server uses the 16 MiB default, above tonic's own 4 MiB. The 8 MiB
    // payload does not match the shape, so the handler rejects it, but not for its size.
    let under_limit = client
        .model_infer(request(vec![0; 8 * 1024 * 1024]))
        .await
        .expect_err("the payload does not match the shape");
    let oversized = client
        .model_infer(request(vec![0; 17 * 1024 * 1024]))
        .await
        .expect_err("a 17 MiB request must be rejected");
    let ok = client
        .model_infer(request(le_bytes(&[1.0, 2.0, 3.0, 4.0])))
        .await;

    assert_ne!(under_limit.code(), tonic::Code::OutOfRange, "{under_limit}");
    assert_eq!(oversized.code(), tonic::Code::OutOfRange, "{oversized}");
    assert!(ok.is_ok(), "a valid request after it must succeed: {ok:?}");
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

#[tokio::test(flavor = "multi_thread")]
async fn loading_a_model_outside_the_repository_is_400() {
    let repo = onnx_repo("load_outside", false);
    let outside = repo.parent().unwrap().join("load_outside_escape");
    let _ = std::fs::remove_dir_all(&outside);
    let version = model_dir(
        outside.parent().unwrap(),
        "load_outside_escape",
        "platform: \"onnxruntime_onnx\"\nmax_batch_size: 8\n",
    );
    std::fs::write(version.join("model.onnx"), onnx_model("image", "logits")).unwrap();
    let server = start(repo, true).await.unwrap();

    let (status, body) = http(
        &server,
        "POST",
        "/v2/repository/models/..%2Fload_outside_escape/load",
        "",
    )
    .await;

    assert_eq!(status, 400, "{body}");
    let (_, index) = http(&server, "POST", "/v2/repository/index", "").await;
    assert!(!index.contains("load_outside_escape"), "{index}");
    server.shutdown().await;
}

/// A reload swaps the new version in first, then drains the old pipeline, so no
/// request in flight should fail.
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

/// A reload rereads the file from disk, so a broken file must fail the reload without
/// touching the version already serving.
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

/// `load` and `unload` update `running` and `pipelines` under separate
/// locks, so lifecycle calls on one model can interleave and one ends up joining a
/// pipeline whose model is still in `running`, which never finishes.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn concurrent_lifecycle_calls_on_one_model_do_not_hang() {
    let server = std::sync::Arc::new(
        start(onnx_repo("concurrent_lifecycle", false), true)
            .await
            .unwrap(),
    );

    for round in 0..100 {
        let calls: Vec<_> = ["load", "unload"]
            .iter()
            .cycle()
            .take(8)
            .map(|action| {
                let server = server.clone();
                let path = format!("/v2/repository/models/mobilenet/{action}");
                tokio::spawn(async move { http(&server, "POST", &path, "").await })
            })
            .collect();
        let all = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            for call in calls {
                call.await.unwrap();
            }
        })
        .await;
        assert!(all.is_ok(), "round {round}: a lifecycle call hung");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn default_model_filename_picks_the_onnx_file_and_a_missing_one_fails() {
    let repo = common::fresh_repo("onnx_repos", "default_model_filename");
    for (model, file) in [("renamed", "custom.onnx"), ("missing", "absent.onnx")] {
        let version = model_dir(
            &repo,
            model,
            &format!(
                "platform: \"onnxruntime_onnx\"\nmax_batch_size: 8\ndefault_model_filename: \"{file}\"\n"
            ),
        );
        // `missing` has a model.onnx: Triton does not fall back to it, neither does newt.
        let on_disk = if model == "renamed" {
            file
        } else {
            "model.onnx"
        };
        std::fs::write(version.join(on_disk), onnx_model("image", "logits")).unwrap();
    }
    let server = start(repo, false).await.unwrap();

    let renamed = http(
        &server,
        "POST",
        "/v2/models/renamed/infer",
        &infer_body("image"),
    )
    .await;
    let (_, index) = http(&server, "POST", "/v2/repository/index", "").await;

    assert_eq!(renamed.0, 200, "{}", renamed.1);
    let (state, reason) = index_state(&index, "missing");
    assert_eq!(state, "UNAVAILABLE");
    assert!(reason.contains("absent.onnx"), "{reason}");
    server.shutdown().await;
}
