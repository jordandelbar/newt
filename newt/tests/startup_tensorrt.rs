#![cfg(feature = "tensorrt")]

use std::net::TcpListener;
use std::process::Command;

const REPO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../model_repository");

#[test]
#[ignore = "requires CUDA, TensorRT and the repository engines"]
fn a_taken_port_after_the_engines_load_exits_cleanly() {
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let grpc = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_newt"))
        .env("MODEL_REPOSITORY", REPO)
        .env("HTTP_ADDR", taken.local_addr().unwrap().to_string())
        .env("GRPC_ADDR", grpc.to_string())
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(1), "newt exited with {status}");
}
