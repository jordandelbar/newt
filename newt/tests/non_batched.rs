#![cfg(all(any(feature = "ort-cpu", feature = "tract"), not(feature = "ort-cuda")))]

mod common;

use common::{fresh_repo, http, model_dir, onnx_doubling_model_shaped, start};
use rstest::rstest;
use serde_json::{Value, json};

const CONFIG: &str = "platform: \"onnxruntime_onnx\"\nmax_batch_size: 0\n";

fn repo(name: &str, shape: &[i64], config: &str) -> std::path::PathBuf {
    let repo = fresh_repo("non_batched_repos", &format!("{name}{shape:?}"));
    let version = model_dir(&repo, "m", config);
    std::fs::write(
        version.join("model.onnx"),
        onnx_doubling_model_shaped(shape),
    )
    .unwrap();
    repo
}

fn body(shape: &[usize]) -> String {
    let values: Vec<f32> = (0..shape.iter().product::<usize>())
        .map(|value| value as f32)
        .collect();
    json!({"inputs": [{"name": "x", "shape": shape, "datatype": "FP32", "data": values}]})
        .to_string()
}

fn doubled(shape: &[usize]) -> Value {
    json!(
        (0..shape.iter().product::<usize>())
            .map(|value| 2.0 * value as f32)
            .collect::<Vec<_>>()
    )
}

#[rstest]
#[case::leading_one(&[1, 4])]
#[case::no_leading_one(&[4])]
#[case::dynamic_first_dim(&[-1, 4])]
#[case::fully_dynamic(&[-1, 3, -1])]
#[tokio::test(flavor = "multi_thread")]
async fn metadata_reports_the_shapes_as_written(#[case] shape: &[i64]) {
    let server = start(repo("metadata", shape, CONFIG), true).await.unwrap();

    let (status, body) = http(&server, "GET", "/v2/models/m", "").await;

    assert_eq!(status, 200, "{body}");
    let metadata: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(metadata["inputs"][0]["shape"], json!(shape));
    assert_eq!(metadata["outputs"][0]["shape"], json!(shape));
    server.shutdown().await;
}

#[rstest]
#[case::leading_one(&[1, 4], &[1, 4])]
#[case::no_leading_one(&[4], &[4])]
#[case::first_dim_is_not_a_batch(&[-1, 4], &[3, 4])]
#[case::zero_in_a_dynamic_dim(&[-1, 4], &[0, 4])]
#[tokio::test(flavor = "multi_thread")]
async fn a_request_of_the_full_shape_gets_the_whole_output(
    #[case] model: &[i64],
    #[case] request: &[usize],
) {
    let server = start(repo(&format!("infer{request:?}"), model, CONFIG), true)
        .await
        .unwrap();

    let (status, body) = http(&server, "POST", "/v2/models/m/infer", &body(request)).await;

    assert_eq!(status, 200, "{body}");
    let response: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(response["outputs"][0]["shape"], json!(request));
    assert_eq!(response["outputs"][0]["data"], doubled(request));
    server.shutdown().await;
}

#[rstest]
#[case::extra_leading_one(&[4], &[1, 4], "[4]", "[1,4]")]
#[case::missing_leading_one(&[1, 4], &[4], "[1,4]", "[4]")]
#[case::wrong_fixed_first_dim(&[1, 4], &[2, 4], "[1,4]", "[2,4]")]
#[tokio::test(flavor = "multi_thread")]
async fn a_request_of_another_shape_gets_tritons_message(
    #[case] model: &[i64],
    #[case] request: &[usize],
    #[case] expected: &str,
    #[case] got: &str,
) {
    let server = start(repo(&format!("mismatch{request:?}"), model, CONFIG), true)
        .await
        .unwrap();

    let (status, body) = http(&server, "POST", "/v2/models/m/infer", &body(request)).await;

    assert_eq!(status, 400, "{body}");
    let triton =
        format!("unexpected shape for input 'x' for model 'm'. Expected {expected}, got {got}.");
    assert!(body.contains(&triton), "{body}");
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn requests_sent_together_are_never_merged() {
    let config = "platform: \"onnxruntime_onnx\"\nmax_batch_size: 0\n\
                  dynamic_batching { max_queue_delay_microseconds: 50000 }\n";
    let server = start(repo("never_merged", &[-1, 4], config), true)
        .await
        .unwrap();

    let (body_two, body_three) = (body(&[2, 4]), body(&[3, 4]));
    let (two, three) = tokio::join!(
        http(&server, "POST", "/v2/models/m/infer", &body_two),
        http(&server, "POST", "/v2/models/m/infer", &body_three),
    );

    for ((status, body), shape) in [(two, [2, 4]), (three, [3, 4])] {
        assert_eq!(status, 200, "{body}");
        let response: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(response["outputs"][0]["shape"], json!(shape));
        assert_eq!(response["outputs"][0]["data"], doubled(&shape));
    }
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_scalar_input_is_refused_at_load() {
    let error = start(repo("scalar", &[], CONFIG), true)
        .await
        .err()
        .expect("a rank 0 model must not load");

    assert!(error.contains("failed to load"), "{error}");
}
