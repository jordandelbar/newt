// Each test binary uses a different subset of these helpers.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use newt::{Config, Repository, Server};
use prost::Message;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

mod pb {
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

pub const FEATURES: usize = 4;
pub const CLASSES: usize = 2;

/// Weights of the generated model: `[x0 + x2, x1 + x3]`.
const WEIGHTS: [f32; FEATURES * CLASSES] = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];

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
    shaped(name, &[-1, items as i64])
}

/// `-1` becomes a named dynamic dimension.
fn shaped(name: &str, shape: &[i64]) -> pb::ValueInfoProto {
    use pb::tensor_shape_proto::{Dimension, dimension::Value};
    let dim = |index: usize, size: i64| Dimension {
        value: Some(if size == -1 {
            Value::DimParam(format!("d{index}"))
        } else {
            Value::DimValue(size)
        }),
        ..Default::default()
    };
    pb::ValueInfoProto {
        name: Some(name.to_string()),
        r#type: Some(pb::TypeProto {
            value: Some(pb::type_proto::Value::TensorType(pb::type_proto::Tensor {
                elem_type: Some(pb::tensor_proto::DataType::Float as i32),
                shape: Some(pb::TensorShapeProto {
                    dim: shape
                        .iter()
                        .enumerate()
                        .map(|(index, &size)| dim(index, size))
                        .collect(),
                }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Wiped first so a rerun never sees the previous run's models.
pub fn fresh_repo(group: &str, name: &str) -> PathBuf {
    let repo = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(group)
        .join(name);
    let _ = std::fs::remove_dir_all(&repo);
    std::fs::create_dir_all(&repo).unwrap();
    repo
}

pub fn model_dir(repo: &Path, model: &str, config: &str) -> PathBuf {
    let version = repo.join(model).join("1");
    std::fs::create_dir_all(&version).unwrap();
    std::fs::write(repo.join(model).join("config.pbtxt"), config).unwrap();
    version
}

/// `broken` gives mobilenet a garbage model so that it fails to load.
pub fn onnx_repo(name: &str, broken: bool) -> PathBuf {
    let repo = fresh_repo("onnx_repos", name);
    for (model, input, output) in [
        ("image_classifier", "image", "logits"),
        ("mobilenet", "input", "output"),
    ] {
        let version = model_dir(
            &repo,
            model,
            "platform: \"onnxruntime_onnx\"\nmax_batch_size: 8\ndynamic_batching { max_queue_delay_microseconds: 2000 }\n",
        );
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
        exit_timeout: std::time::Duration::from_secs(25),
        grpc_max_request_bytes: 16 * 1024 * 1024,
        http_max_request_bytes: 16 * 1024 * 1024,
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

/// `doubled = x + x`: every output can be checked exactly against its own input.
pub fn onnx_doubling_model(features: usize) -> Vec<u8> {
    onnx_doubling_model_shaped(&[-1, features as i64])
}

/// `doubled = x + x` with `x` and `doubled` of exactly `shape`.
pub fn onnx_doubling_model_shaped(shape: &[i64]) -> Vec<u8> {
    one_node_model("Add", &["x", "x"], "doubled", shape, shape)
}

/// `transposed = xᵀ`: its output shape is unrelated to its input's first dimension.
pub fn onnx_transposing_model(input: &[i64], output: &[i64]) -> Vec<u8> {
    one_node_model("Transpose", &["x"], "transposed", input, output)
}

fn one_node_model(
    op: &str,
    node_inputs: &[&str],
    output: &str,
    input_shape: &[i64],
    output_shape: &[i64],
) -> Vec<u8> {
    pb::ModelProto {
        ir_version: Some(8),
        opset_import: vec![pb::OperatorSetIdProto {
            domain: Some(String::new()),
            version: Some(13),
        }],
        graph: Some(pb::GraphProto {
            name: Some(op.to_lowercase()),
            node: vec![pb::NodeProto {
                input: node_inputs.iter().map(|name| name.to_string()).collect(),
                output: vec![output.to_string()],
                op_type: Some(op.to_string()),
                ..Default::default()
            }],
            input: vec![shaped("x", input_shape)],
            output: vec![shaped(output, output_shape)],
            ..Default::default()
        }),
        ..Default::default()
    }
    .encode_to_vec()
}

/// The batching delay is long so that requests sent together land in the same batch.
pub fn multi_output_repo(name: &str) -> PathBuf {
    let repo = fresh_repo("multi_output_repos", name);
    let version = model_dir(
        &repo,
        "multi_output",
        "platform: \"onnxruntime_onnx\"\nmax_batch_size: 8\ndynamic_batching { max_queue_delay_microseconds: 50000 }\n",
    );
    std::fs::write(version.join("model.onnx"), onnx_multi_output_model()).unwrap();
    repo
}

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

pub fn le_bytes(floats: &[f32]) -> Vec<u8> {
    floats.iter().flat_map(|f| f.to_le_bytes()).collect()
}

pub fn from_le_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}
