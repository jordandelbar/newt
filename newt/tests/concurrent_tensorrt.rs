#![cfg(feature = "tensorrt")]

mod common;

use common::{fresh_repo, from_le_bytes, le_bytes, model_dir, onnx_doubling_model, start};
use newt::proto::{
    ModelInferRequest, grpc_inference_service_client::GrpcInferenceServiceClient,
    model_infer_request::InferInputTensor,
};
use rstest::rstest;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

// 1 MB per row: uploading a batch takes long enough that the next batch is packed and
// uploaded while the previous one is still on the GPU, which is when buffers could mix.
const FEATURES: usize = 262_144;
const CLIENTS: usize = 64;
const REQUESTS_PER_CLIENT: usize = 16;

fn engine() -> &'static (PathBuf, String) {
    static ENGINE: OnceLock<(PathBuf, String)> = OnceLock::new();
    ENGINE.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("doubling_engine");
        std::fs::create_dir_all(&dir).unwrap();
        let onnx = dir.join("model.onnx");
        std::fs::write(&onnx, onnx_doubling_model(FEATURES)).unwrap();
        let engine = dir.join("model.fp32.engine");
        let root = std::env::var("TENSORRT_ROOT").unwrap_or("/usr/local/tensorrt".into());
        let status = Command::new(format!("{root}/bin/trtexec"))
            .arg(format!("--onnx={}", onnx.display()))
            .arg(format!("--minShapes=x:1x{FEATURES}"))
            .arg(format!("--optShapes=x:8x{FEATURES}"))
            .arg(format!("--maxShapes=x:8x{FEATURES}"))
            .args(["--versionCompatible", "--excludeLeanRuntime"])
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

// No batching delay, so batches follow each other back to back.
fn doubling_repo(instances: u32) -> PathBuf {
    let (engine, cc) = engine();
    let repo = fresh_repo("concurrent_tensorrt", &format!("instances_{instances}"));
    let version = model_dir(
        &repo,
        "doubling",
        &format!(
            "platform: \"tensorrt_plan\"\nmax_batch_size: 8\n\
             dynamic_batching {{ max_queue_delay_microseconds: 0 }}\n\
             instance_group [ {{ count: {instances} kind: KIND_GPU }} ]\n\
             cc_model_filenames [ {{ key: \"{cc}\" value: \"model.fp32.engine\" }} ]\n"
        ),
    );
    std::os::unix::fs::symlink(engine, version.join("model.fp32.engine")).unwrap();
    repo
}

// Values stay exact in fp32 and after doubling, and no two requests share an input.
fn input_of(request: usize) -> Vec<f32> {
    (0..FEATURES)
        .map(|i| request as f32 + (i % 1024) as f32 / 1024.0)
        .collect()
}

fn infer_request(request: usize) -> ModelInferRequest {
    ModelInferRequest {
        model_name: "doubling".to_string(),
        inputs: vec![InferInputTensor {
            name: "x".to_string(),
            datatype: "FP32".to_string(),
            shape: vec![1, FEATURES as i64],
            ..Default::default()
        }],
        raw_input_contents: vec![le_bytes(&input_of(request)).into()],
        ..Default::default()
    }
}

#[rstest]
#[case::one_instance(1)]
#[case::two_instances(2)]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires CUDA, TensorRT and trtexec"]
async fn every_concurrent_request_gets_the_result_of_its_own_input(#[case] instances: u32) {
    let server = start(doubling_repo(instances), true).await.unwrap();
    let client = GrpcInferenceServiceClient::connect(format!("http://{}", server.grpc_addr()))
        .await
        .unwrap();

    let mut clients = tokio::task::JoinSet::new();
    for first in (0..CLIENTS * REQUESTS_PER_CLIENT).step_by(REQUESTS_PER_CLIENT) {
        let mut client = client.clone();
        clients.spawn(async move {
            for request in first..first + REQUESTS_PER_CLIENT {
                let response = client
                    .model_infer(infer_request(request))
                    .await
                    .unwrap()
                    .into_inner();
                let doubled = from_le_bytes(&response.raw_output_contents[0]);
                let expected: Vec<f32> = input_of(request).iter().map(|v| v * 2.0).collect();
                assert!(
                    doubled == expected,
                    "request {request} did not get its own result: first value {}, expected {}",
                    doubled[0],
                    expected[0]
                );
            }
        });
    }
    while let Some(finished) = clients.join_next().await {
        finished.unwrap();
    }

    drop(client);
    server.shutdown().await;
}
