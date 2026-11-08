//! Shared by the integration tests: a generated ONNX model, a repository
//! around it, a server on free ports, and a plain HTTP client.

// Each test binary uses a different subset of these helpers.
#![allow(dead_code)]

use newt::{Config, Repository, Server};
use prost::Message;
use std::path::{Path, PathBuf};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

mod pb {
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

pub const FEATURES: usize = 4;
pub const CLASSES: usize = 2;

/// Weights of the generated model: `[x0 + x2, x1 + x3]`.
const WEIGHTS: [f32; FEATURES * CLASSES] = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];

/// A one-node ONNX model, `output = input x WEIGHTS`, with a dynamic batch.
pub fn onnx_model(input: &str, output: &str) -> Vec<u8> {
    let weights = pb::TensorProto {
        name: Some("weights".to_string()),
        dims: vec![FEATURES as i64, CLASSES as i64],
        data_type: Some(pb::tensor_proto::DataType::Float as i32),
        float_data: WEIGHTS.to_vec(),
        ..Default::default()
    };
    let matmul = pb::NodeProto {
        input: vec![input.to_string(), "weights".to_string()],
        output: vec![output.to_string()],
        op_type: Some("MatMul".to_string()),
        ..Default::default()
    };
    pb::ModelProto {
        ir_version: Some(8),
        opset_import: vec![pb::OperatorSetIdProto {
            domain: Some(String::new()),
            version: Some(13),
        }],
        graph: Some(pb::GraphProto {
            name: Some("matmul".to_string()),
            node: vec![matmul],
            initializer: vec![weights],
            input: vec![batched(input, FEATURES)],
            output: vec![batched(output, CLASSES)],
            ..Default::default()
        }),
        ..Default::default()
    }
    .encode_to_vec()
}

fn batched(name: &str, items: usize) -> pb::ValueInfoProto {
    use pb::tensor_shape_proto::{Dimension, dimension::Value};
    let dim = |value| Dimension {
        value: Some(value),
        ..Default::default()
    };
    pb::ValueInfoProto {
        name: Some(name.to_string()),
        r#type: Some(pb::TypeProto {
            value: Some(pb::type_proto::Value::TensorType(pb::type_proto::Tensor {
                elem_type: Some(pb::tensor_proto::DataType::Float as i32),
                shape: Some(pb::TensorShapeProto {
                    dim: vec![
                        dim(Value::DimParam("batch".to_string())),
                        dim(Value::DimValue(items as i64)),
                    ],
                }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// A repository in a temp dir with two generated models, served by whatever
/// ONNX backend is compiled in (ORT on CPU, or tract). `broken` replaces
/// mobilenet's model with garbage so that it fails to load.
pub fn onnx_repo(name: &str, broken: bool) -> PathBuf {
    let repo = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("onnx_repos")
        .join(name);
    let _ = std::fs::remove_dir_all(&repo);
    for (model, input, output) in [
        ("image_classifier", "image", "logits"),
        ("mobilenet", "input", "output"),
    ] {
        let version = repo.join(model).join("1");
        std::fs::create_dir_all(&version).unwrap();
        std::fs::write(
            repo.join(model).join("config.pbtxt"),
            "platform: \"onnxruntime_onnx\"\nmax_batch_size: 8\ndynamic_batching { max_queue_delay_microseconds: 2000 }\n",
        )
        .unwrap();
        let onnx = if broken && model == "mobilenet" {
            b"not an onnx model".to_vec()
        } else {
            onnx_model(input, output)
        };
        std::fs::write(version.join("model.onnx"), onnx).unwrap();
    }
    repo
}

pub async fn start(repository: impl Into<PathBuf>, exit_on_error: bool) -> Result<Server, String> {
    Server::start(Config {
        repository: Repository::new(repository),
        http_addr: "127.0.0.1:0".parse().unwrap(),
        grpc_addr: "127.0.0.1:0".parse().unwrap(),
        exit_on_error,
    })
    .await
}

pub async fn http(server: &Server, method: &str, path: &str, body: &str) -> (u16, String) {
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

/// One JSON infer request with input `[1, 2, 3, 4]`, answered with `[4, 6]`.
pub fn infer_body(input: &str) -> String {
    format!(
        r#"{{"inputs":[{{"name":"{input}","shape":[1,{FEATURES}],"datatype":"FP32","data":[1,2,3,4]}}]}}"#
    )
}

/// Outputs listed out of alphabetical order, with different widths, so that a
/// response pairing a name with another output's data cannot pass by accident.
pub fn onnx_multi_output_model() -> Vec<u8> {
    let weights = pb::TensorProto {
        name: Some("weights".to_string()),
        dims: vec![FEATURES as i64, CLASSES as i64],
        data_type: Some(pb::tensor_proto::DataType::Float as i32),
        float_data: WEIGHTS.to_vec(),
        ..Default::default()
    };
    let node = |op: &str, inputs: &[&str], output: &str| pb::NodeProto {
        input: inputs.iter().map(|name| name.to_string()).collect(),
        output: vec![output.to_string()],
        op_type: Some(op.to_string()),
        ..Default::default()
    };
    pb::ModelProto {
        ir_version: Some(8),
        opset_import: vec![pb::OperatorSetIdProto {
            domain: Some(String::new()),
            version: Some(13),
        }],
        graph: Some(pb::GraphProto {
            name: Some("multi_output".to_string()),
            node: vec![
                node("MatMul", &["x", "weights"], "scores"),
                node("Add", &["x", "x"], "doubled"),
                node("Neg", &["scores"], "negated"),
            ],
            initializer: vec![weights],
            input: vec![batched("x", FEATURES)],
            output: vec![
                batched("scores", CLASSES),
                batched("doubled", FEATURES),
                batched("negated", CLASSES),
            ],
            ..Default::default()
        }),
        ..Default::default()
    }
    .encode_to_vec()
}

/// A repository with one `multi_output` model. The batching delay is long so that
/// requests sent together land in the same batch.
pub fn multi_output_repo(name: &str) -> PathBuf {
    let repo = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("multi_output_repos")
        .join(name);
    let _ = std::fs::remove_dir_all(&repo);
    let version = repo.join("multi_output").join("1");
    std::fs::create_dir_all(&version).unwrap();
    std::fs::write(
        repo.join("multi_output").join("config.pbtxt"),
        "platform: \"onnxruntime_onnx\"\nmax_batch_size: 8\ndynamic_batching { max_queue_delay_microseconds: 50000 }\n",
    )
    .unwrap();
    std::fs::write(version.join("model.onnx"), onnx_multi_output_model()).unwrap();
    repo
}

/// Like `http`, for responses that carry binary tensors: returns the status, the
/// raw header block and the body bytes.
pub async fn http_bytes(server: &Server, path: &str, body: &str) -> (u16, String, Vec<u8>) {
    let mut stream = tokio::net::TcpStream::connect(server.http_addr())
        .await
        .unwrap();
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head = String::from_utf8(raw[..split].to_vec()).unwrap();
    (
        head[9..12].parse().unwrap(),
        head,
        raw[split + 4..].to_vec(),
    )
}
