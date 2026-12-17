#![cfg(feature = "tensorrt")]

mod common;

use std::path::{Path, PathBuf};

use common::{fresh_repo, http, model_dir};
use newt::Server;

const REPO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../model_repository");

// Degraded mode, so a refused model shows its reason instead of failing startup.
async fn start_degraded(repository: impl Into<PathBuf>) -> Server {
    common::start(repository, false).await.unwrap()
}

async fn settled(server: &Server) {
    for _ in 0..100 {
        if http(server, "GET", "/v2/health/ready", "").await.0 == 200 {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("models did not settle");
}

fn mobilenet_repo(name: &str, config: &str) -> PathBuf {
    let repo = fresh_repo("server_tensorrt", name);
    let version = model_dir(&repo, "mobilenet", config);
    std::os::unix::fs::symlink(
        Path::new(REPO).join("mobilenet/1/sm_75.fp16.engine"),
        version.join("sm_75.fp16.engine"),
    )
    .unwrap();
    repo
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires CUDA, TensorRT and the repository engines"]
async fn both_real_models_load_with_the_engine_for_this_gpu() {
    let server = start_degraded(REPO).await;
    settled(&server).await;
    for model in ["image_classifier", "mobilenet"] {
        let (status, body) = http(&server, "GET", &format!("/v2/models/{model}"), "").await;
        assert_eq!(status, 200, "{model}: {body}");
        assert!(body.contains(r#""platform":"tensorrt_plan""#), "{body}");
        assert!(body.contains("[-1,1000]"), "{model} output shape: {body}");
    }
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires CUDA, TensorRT and the repository engines"]
async fn max_batch_above_the_engine_profile_is_refused() {
    let repo = mobilenet_repo(
        "too_big",
        "platform: \"tensorrt_plan\"\nmax_batch_size: 32\ncc_model_filenames [ { key: \"7.5\" value: \"sm_75.fp16.engine\" } ]\n",
    );
    let server = start_degraded(repo).await;
    settled(&server).await;
    let (status, body) = http(&server, "GET", "/v2/models/mobilenet", "").await;
    assert_eq!(status, 503);
    assert!(
        body.contains("32") && body.contains("maximum batch 8"),
        "should name both batch sizes: {body}"
    );
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires CUDA, TensorRT and the repository engines"]
async fn no_engine_for_this_gpu_is_a_clear_error() {
    let repo = mobilenet_repo(
        "other_gpu",
        "platform: \"tensorrt_plan\"\nmax_batch_size: 8\ncc_model_filenames [ { key: \"8.9\" value: \"sm_89.fp16.engine\" } ]\n",
    );
    let server = start_degraded(repo).await;
    settled(&server).await;
    let (status, body) = http(&server, "GET", "/v2/models/mobilenet", "").await;
    assert_eq!(status, 503);
    // Triton falls back to model.plan when this GPU is not listed, so newt does too.
    assert!(
        body.contains("model.plan for compute capability 7.5"),
        "should name the file and this GPU: {body}"
    );
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires CUDA, TensorRT and the repository engines"]
async fn an_engine_named_model_plan_loads_without_cc_model_filenames() {
    let repo = mobilenet_repo(
        "model_plan",
        "platform: \"tensorrt_plan\"\nmax_batch_size: 8\n",
    );
    let version = repo.join("mobilenet/1");
    std::fs::rename(
        version.join("sm_75.fp16.engine"),
        version.join("model.plan"),
    )
    .unwrap();
    let server = start_degraded(repo).await;
    settled(&server).await;

    let (status, body) = http(&server, "GET", "/v2/models/mobilenet", "").await;

    assert_eq!(status, 200, "{body}");
    server.shutdown().await;
}
