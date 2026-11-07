#![cfg(feature = "tensorrt")]

use newt::{Config, Repository, Server};
use std::path::{Path, PathBuf};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const REPO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../model_repository");

async fn start(repository: impl Into<PathBuf>) -> Server {
    Server::start(Config {
        repository: Repository::new(repository),
        http_addr: "127.0.0.1:0".parse().unwrap(),
        grpc_addr: "127.0.0.1:0".parse().unwrap(),
        // Degraded mode, so a refused model shows its reason instead of failing startup.
        exit_on_error: false,
    })
    .await
    .unwrap()
}

async fn http(server: &Server, path: &str) -> (u16, String) {
    let mut stream = tokio::net::TcpStream::connect(server.http_addr())
        .await
        .unwrap();
    let request = format!("GET {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).await.unwrap();
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (raw[9..12].parse().unwrap(), body)
}

/// Wait until every model has settled (loaded or failed).
async fn settled(server: &Server) {
    for _ in 0..100 {
        if http(server, "/v2/health/ready").await.0 == 200 {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("models did not settle");
}

fn mobilenet_repo(name: &str, config: &str) -> PathBuf {
    let repo = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("server_tensorrt")
        .join(name);
    let _ = std::fs::remove_dir_all(&repo);
    let version = repo.join("mobilenet/1");
    std::fs::create_dir_all(&version).unwrap();
    std::os::unix::fs::symlink(
        Path::new(REPO).join("mobilenet/1/sm_75.fp16.engine"),
        version.join("sm_75.fp16.engine"),
    )
    .unwrap();
    std::fs::write(repo.join("mobilenet/config.pbtxt"), config).unwrap();
    repo
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires CUDA, TensorRT and the repository engines"]
async fn both_real_models_load_with_the_engine_for_this_gpu() {
    let server = start(REPO).await;
    settled(&server).await;
    for model in ["image_classifier", "mobilenet"] {
        let (status, body) = http(&server, &format!("/v2/models/{model}")).await;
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
    let server = start(repo).await;
    settled(&server).await;
    let (status, body) = http(&server, "/v2/models/mobilenet").await;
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
    let server = start(repo).await;
    settled(&server).await;
    let (status, body) = http(&server, "/v2/models/mobilenet").await;
    assert_eq!(status, 503);
    assert!(
        body.contains("compute capability 7.5"),
        "should name this GPU: {body}"
    );
    server.shutdown().await;
}
