#![allow(dead_code)]

use crate::engine::Job;
use std::time::Duration;
use tokio::sync::mpsc;

pub(crate) async fn exchange(
    method: &str,
    path: &str,
    body: &str,
    sender: mpsc::Sender<Job>,
) -> String {
    let headers = [("Content-Type", "application/json")];
    String::from_utf8_lossy(&exchange_bytes(method, path, &headers, body.as_bytes(), sender).await)
        .into_owned()
}

pub(crate) fn resnet_info() -> crate::model::ModelInfo {
    let tensor = |name: &str, shape: &[i64]| crate::model::TensorInfo {
        name: name.to_string(),
        datatype: "FP32".to_string(),
        shape: shape.to_vec(),
    };
    crate::model::ModelInfo {
        input: tensor("image", &[-1, 3, 224, 224]),
        output: tensor("logits", &[-1, 1000]),
    }
}

pub(crate) fn state(sender: mpsc::Sender<Job>, ready: bool) -> crate::AppState {
    let model = std::sync::OnceLock::new();
    if ready {
        model.set(resnet_info()).ok().unwrap();
    }
    single_model_state(sender, model)
}

pub(crate) fn single_model_state(
    sender: mpsc::Sender<Job>,
    info: std::sync::OnceLock<crate::model::ModelInfo>,
) -> crate::AppState {
    let model = crate::model::Model {
        name: "image_classifier".to_string(),
        job_tx: sender,
        info: std::sync::Arc::new(
            info.into_inner()
                .map(Ok)
                .map(std::sync::OnceLock::from)
                .unwrap_or_default(),
        ),
        version: 1,
        platform: "onnxruntime_onnx".to_string(),
    };
    let models = std::collections::HashMap::from([(model.name.clone(), model)]);
    crate::AppState {
        models: std::sync::Arc::new(crate::models::Models::with_running(
            models.into_values().collect(),
        )),
    }
}

pub(crate) async fn exchange_bytes(
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
    sender: mpsc::Sender<Job>,
) -> Vec<u8> {
    exchange_state(method, path, headers, body, state(sender, true)).await
}

pub(crate) async fn exchange_state(
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
    app_state: crate::AppState,
) -> Vec<u8> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, crate::app(app_state)).await.unwrap();
    });
    let mut wire = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n").into_bytes();
    for (name, value) in headers {
        wire.extend(format!("{name}: {value}\r\n").bytes());
    }
    wire.extend(
        format!(
            "Content-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .bytes(),
    );
    wire.extend_from_slice(body);
    let response = tokio::time::timeout(Duration::from_secs(3), async {
        let mut socket = tokio::net::TcpStream::connect(address).await.unwrap();
        socket.write_all(&wire).await.unwrap();
        let mut response = Vec::new();
        socket.read_to_end(&mut response).await.unwrap();
        response
    })
    .await;
    server.abort();
    let _ = server.await;
    response.expect("HTTP request did not complete")
}

pub(crate) fn split(response: &str) -> (u16, Option<serde_json::Value>) {
    let status = response[9..12].parse().unwrap();
    let body = response
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .unwrap_or("");
    (status, serde_json::from_str(body).ok())
}
