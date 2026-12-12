#![cfg(feature = "tensorrt")]

mod common;

use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
};

use common::{
    fresh_repo, from_le_bytes, http, le_bytes, model_dir, onnx_multi_output_model, start,
};
use newt::proto::{
    ModelInferRequest,
    grpc_inference_service_client::GrpcInferenceServiceClient,
    model_infer_request::{InferInputTensor, InferRequestedOutputTensor},
};
use serde_json::{Value, json};

// Engines are tied to a GPU and a TensorRT version, so the test builds its own. fp32 keeps
// the expected values exact.
fn engine() -> &'static (PathBuf, String) {
    static ENGINE: OnceLock<(PathBuf, String)> = OnceLock::new();
    ENGINE.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("multi_output_engine");
        std::fs::create_dir_all(&dir).unwrap();
        let onnx = dir.join("model.onnx");
        std::fs::write(&onnx, onnx_multi_output_model()).unwrap();
        let engine = dir.join("model.fp32.engine");
        let root = std::env::var("TENSORRT_ROOT").unwrap_or("/usr/local/tensorrt".into());
        let status = Command::new(format!("{root}/bin/trtexec"))
            .arg(format!("--onnx={}", onnx.display()))
            .args([
                "--minShapes=x:1x4",
                "--optShapes=x:8x4",
                "--maxShapes=x:8x4",
                "--versionCompatible",
                "--excludeLeanRuntime",
            ])
            .arg(format!("--saveEngine={}", engine.display()))
            .stdout(std::process::Stdio::null())
            .status()
            .expect("trtexec not found, set TENSORRT_ROOT");
        assert!(status.success(), "trtexec failed to build the engine");
        let cc = Command::new("nvidia-smi")
            .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
            .output()
            .expect("nvidia-smi not found");
        let cc = String::from_utf8(cc.stdout)
            .unwrap()
            .lines()
            .next()
            .unwrap()
            .trim()
            .to_string();
        (engine, cc)
    })
}

/// Two instances, so rows go through both execution contexts. The batching delay is long
/// so that requests sent together land in the same batch.
fn tensorrt_repo(name: &str) -> PathBuf {
    let (engine, cc) = engine();
    let repo = fresh_repo("multi_output_tensorrt", name);
    let version = model_dir(
        &repo,
        "multi_output",
        &format!(
            "platform: \"tensorrt_plan\"\nmax_batch_size: 8\n\
             dynamic_batching {{ max_queue_delay_microseconds: 50000 }}\n\
             instance_group [ {{ count: 2 kind: KIND_GPU }} ]\n\
             cc_model_filenames [ {{ key: \"{cc}\" value: \"model.fp32.engine\" }} ]\n"
        ),
    );
    std::os::unix::fs::symlink(engine, version.join("model.fp32.engine")).unwrap();
    repo
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires CUDA, TensorRT and trtexec"]
async fn metadata_lists_every_engine_output_in_config_order() {
    let server = start(tensorrt_repo("metadata"), true).await.unwrap();

    let (status, body) = http(&server, "GET", "/v2/models/multi_output", "").await;

    assert_eq!(status, 200, "{body}");
    let metadata: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(metadata["platform"], "tensorrt_plan");
    assert_eq!(
        metadata["outputs"],
        json!([
            {"name": "scores", "datatype": "FP32", "shape": [-1, 2]},
            {"name": "doubled", "datatype": "FP32", "shape": [-1, 4]},
            {"name": "negated", "datatype": "FP32", "shape": [-1, 2]},
        ])
    );
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires CUDA, TensorRT and trtexec"]
async fn http_infer_returns_every_output_with_its_own_values() {
    let server = start(tensorrt_repo("http_all"), true).await.unwrap();
    let request = json!({
        "inputs": [{"name": "x", "shape": [1, 4], "datatype": "FP32", "data": [1, 2, 3, 4]}],
    });

    let (status, body) = http(
        &server,
        "POST",
        "/v2/models/multi_output/infer",
        &request.to_string(),
    )
    .await;

    assert_eq!(status, 200, "{body}");
    let response: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        response["outputs"],
        json!([
            {"name": "doubled", "datatype": "FP32", "shape": [1, 4], "data": [2.0, 4.0, 6.0, 8.0]},
            {"name": "negated", "datatype": "FP32", "shape": [1, 2], "data": [-4.0, -6.0]},
            {"name": "scores", "datatype": "FP32", "shape": [1, 2], "data": [4.0, 6.0]},
        ])
    );
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires CUDA, TensorRT and trtexec"]
async fn grpc_infer_pairs_each_requested_output_with_its_own_bytes() {
    let server = start(tensorrt_repo("grpc_subset"), true).await.unwrap();
    let mut client = GrpcInferenceServiceClient::connect(format!("http://{}", server.grpc_addr()))
        .await
        .unwrap();
    let request = ModelInferRequest {
        model_name: "multi_output".into(),
        inputs: vec![InferInputTensor {
            name: "x".into(),
            datatype: "FP32".into(),
            shape: vec![1, 4],
            ..Default::default()
        }],
        raw_input_contents: vec![le_bytes(&[1.0, 2.0, 3.0, 4.0]).into()],
        outputs: vec![
            InferRequestedOutputTensor {
                name: "scores".into(),
                ..Default::default()
            },
            InferRequestedOutputTensor {
                name: "doubled".into(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let response = client.model_infer(request).await.unwrap().into_inner();

    let names: Vec<&str> = response.outputs.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names, vec!["doubled", "scores"]);
    assert_eq!(
        from_le_bytes(&response.raw_output_contents[0]),
        vec![2.0, 4.0, 6.0, 8.0]
    );
    assert_eq!(
        from_le_bytes(&response.raw_output_contents[1]),
        vec![4.0, 6.0]
    );
    // Drop the client first: graceful shutdown waits for open connections.
    drop(client);
    server.shutdown().await;
}

// A batch smaller than the engine's max: each output's copy and split must use this
// batch's size, not the buffer's capacity.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires CUDA, TensorRT and trtexec"]
async fn requests_batched_together_each_get_their_own_row_of_every_output() {
    let server = start(tensorrt_repo("batched"), true).await.unwrap();
    let request = |k: f32| {
        json!({
            "inputs": [{"name": "x", "shape": [1, 4], "datatype": "FP32", "data": [k, 2.0 * k, 3.0 * k, 4.0 * k]}],
        })
        .to_string()
    };
    let (one, two, three) = (request(1.0), request(2.0), request(3.0));

    let (first, second, third) = tokio::join!(
        http(&server, "POST", "/v2/models/multi_output/infer", &one),
        http(&server, "POST", "/v2/models/multi_output/infer", &two),
        http(&server, "POST", "/v2/models/multi_output/infer", &three),
    );

    for ((status, body), k) in [(first, 1.0), (second, 2.0), (third, 3.0)] {
        assert_eq!(status, 200, "{body}");
        let response: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            response["outputs"][0]["data"],
            json!([2.0 * k, 4.0 * k, 6.0 * k, 8.0 * k])
        );
        assert_eq!(response["outputs"][1]["data"], json!([-4.0 * k, -6.0 * k]));
        assert_eq!(response["outputs"][2]["data"], json!([4.0 * k, 6.0 * k]));
    }
    server.shutdown().await;
}
