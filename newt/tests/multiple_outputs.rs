#![cfg(all(any(feature = "ort-cpu", feature = "tract"), not(feature = "ort-cuda")))]

mod common;

use common::{http, http_bytes, multi_output_repo, start};
use newt::proto::{
    ModelInferRequest,
    grpc_inference_service_client::GrpcInferenceServiceClient,
    model_infer_request::{InferInputTensor, InferRequestedOutputTensor},
};
use serde_json::{Value, json};

fn from_le_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn http_metadata_lists_every_output_in_config_order() {
    let server = start(multi_output_repo("http_metadata"), true)
        .await
        .unwrap();

    let (status, body) = http(&server, "GET", "/v2/models/multi_output", "").await;

    assert_eq!(status, 200, "{body}");
    let metadata: Value = serde_json::from_str(&body).unwrap();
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
async fn http_infer_without_a_list_returns_every_output_sorted_by_name() {
    let server = start(multi_output_repo("http_all"), true).await.unwrap();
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
async fn http_infer_returns_only_the_requested_outputs_each_in_its_own_encoding() {
    let server = start(multi_output_repo("http_subset"), true).await.unwrap();
    let request = json!({
        "inputs": [{"name": "x", "shape": [1, 4], "datatype": "FP32", "data": [1, 2, 3, 4]}],
        "outputs": [
            {"name": "scores"},
            {"name": "negated", "parameters": {"binary_data": true}},
        ],
    });

    let (status, head, body) = http_bytes(
        &server,
        "/v2/models/multi_output/infer",
        &request.to_string(),
    )
    .await;

    assert_eq!(status, 200);
    let header_len: usize = head
        .lines()
        .find_map(|line| line.strip_prefix("inference-header-content-length: "))
        .unwrap()
        .parse()
        .unwrap();
    let response: Value = serde_json::from_slice(&body[..header_len]).unwrap();
    assert_eq!(
        response["outputs"],
        json!([
            {"name": "negated", "datatype": "FP32", "shape": [1, 2], "parameters": {"binary_data_size": 8}},
            {"name": "scores", "datatype": "FP32", "shape": [1, 2], "data": [4.0, 6.0]},
        ])
    );
    assert_eq!(from_le_bytes(&body[header_len..]), vec![-4.0, -6.0]);
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn grpc_infer_pairs_each_requested_output_with_its_own_bytes() {
    let server = start(multi_output_repo("grpc_subset"), true).await.unwrap();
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
        raw_input_contents: vec![
            [1.0f32, 2.0, 3.0, 4.0]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect(),
        ],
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
    assert_eq!(response.outputs[0].shape, vec![1, 4]);
    assert_eq!(response.outputs[1].shape, vec![1, 2]);
    assert_eq!(
        from_le_bytes(&response.raw_output_contents[0]),
        vec![2.0, 4.0, 6.0, 8.0]
    );
    assert_eq!(
        from_le_bytes(&response.raw_output_contents[1]),
        vec![4.0, 6.0]
    );
    // Graceful shutdown waits for open connections to close.
    drop(client);
    server.shutdown().await;
}

// Requests sent together share a batch, so this goes through the backend's split of
// every output back into rows, which the frontend tests replace with a stub.
#[tokio::test(flavor = "multi_thread")]
async fn requests_batched_together_each_get_their_own_row_of_every_output() {
    let server = start(multi_output_repo("batched"), true).await.unwrap();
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
