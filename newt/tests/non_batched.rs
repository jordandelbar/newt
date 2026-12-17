#![cfg(all(any(feature = "ort-cpu", feature = "tract"), not(feature = "ort-cuda")))]

mod common;

use common::{
    fresh_repo, http, model_dir, onnx_doubling_model_shaped, onnx_transposing_model, start,
};
use rstest::rstest;
use serde_json::{Value, json};

const CONFIG: &str = "platform: \"onnxruntime_onnx\"\nmax_batch_size: 0\n";

/// Listing both `input` and `output` turns off Triton's max_batch_size auto-complete.
fn listed(input: &[i64], output: (&str, &[i64]), extra: &str) -> String {
    format!(
        "{CONFIG}input [ {{ name: \"x\" data_type: TYPE_FP32 dims: {input:?} }} ]\n\
         output [ {{ name: \"{}\" data_type: TYPE_FP32 dims: {:?} }} ]\n{extra}",
        output.0, output.1
    )
}

fn repo_with(name: &str, model: Vec<u8>, config: &str) -> std::path::PathBuf {
    let repo = fresh_repo("non_batched_repos", name);
    let version = model_dir(&repo, "m", config);
    std::fs::write(version.join("model.onnx"), model).unwrap();
    repo
}

fn repo(name: &str, shape: &[i64]) -> std::path::PathBuf {
    repo_with(
        &format!("{name}{shape:?}"),
        onnx_doubling_model_shaped(shape),
        &listed(shape, ("doubled", shape), ""),
    )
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
    let server = start(repo("metadata", shape), true).await.unwrap();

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
    let server = start(repo(&format!("infer{request:?}"), model), true)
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
#[case::fixed(&[2, 4], &[4, 2], &[2, 4])]
#[case::dynamic_first_dim(&[-1, 4], &[4, -1], &[3, 4])]
#[case::single_row(&[-1, 4], &[4, -1], &[1, 4])]
#[tokio::test(flavor = "multi_thread")]
async fn the_output_shape_does_not_have_to_follow_the_first_input_dim(
    #[case] model_input: &[i64],
    #[case] model_output: &[i64],
    #[case] request: &[usize],
) {
    let repo = repo_with(
        &format!("transpose{request:?}{model_input:?}"),
        onnx_transposing_model(model_input, model_output),
        &listed(model_input, ("transposed", model_output), ""),
    );
    let server = start(repo, true).await.unwrap();

    let (status, body) = http(&server, "POST", "/v2/models/m/infer", &body(request)).await;

    assert_eq!(status, 200, "{body}");
    let (rows, columns) = (request[0], request[1]);
    let transposed: Vec<f32> = (0..columns)
        .flat_map(|column| (0..rows).map(move |row| (row * columns + column) as f32))
        .collect();
    let response: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(response["outputs"][0]["shape"], json!([columns, rows]));
    assert_eq!(response["outputs"][0]["data"], json!(transposed));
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
    let server = start(repo(&format!("mismatch{request:?}"), model), true)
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
    let config = listed(
        &[-1, 4],
        ("doubled", &[-1, 4]),
        "dynamic_batching { max_queue_delay_microseconds: 50000 }\n",
    );
    let repo = repo_with(
        "never_merged",
        onnx_doubling_model_shaped(&[-1, 4]),
        &config,
    );
    let server = start(repo, true).await.unwrap();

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
    let error = start(
        repo_with("scalar", onnx_doubling_model_shaped(&[]), CONFIG),
        true,
    )
    .await
    .err()
    .expect("a rank 0 model must not load");

    assert!(error.contains("failed to load"), "{error}");
}

#[rstest]
#[case::zero("max_batch_size: 0\n")]
#[case::absent("")]
// Listed dims stay as written when max_batch_size is autofilled, so they leave out the
// batch dimension, as in Triton.
#[case::only_inputs_listed(
    "max_batch_size: 0\ninput [ { name: \"x\" data_type: TYPE_FP32 dims: [4] } ]\n"
)]
#[tokio::test(flavor = "multi_thread")]
async fn a_batchable_model_without_listed_inputs_and_outputs_batches_up_to_four(
    #[case] config: &str,
) {
    let config = format!("platform: \"onnxruntime_onnx\"\n{config}");
    let repo = repo_with(
        &format!("autocomplete{}", config.len()),
        onnx_doubling_model_shaped(&[-1, 4]),
        &config,
    );
    let server = start(repo, true).await.unwrap();

    let four = http(&server, "POST", "/v2/models/m/infer", &body(&[4, 4])).await;
    let five = http(&server, "POST", "/v2/models/m/infer", &body(&[5, 4])).await;

    assert_eq!(four.0, 200, "{}", four.1);
    assert_eq!(five.0, 400, "{}", five.1);
    assert!(
        five.1
            .contains("inference request batch-size must be <= 4 for 'm'"),
        "{}",
        five.1
    );
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_that_cannot_batch_is_refused_when_the_config_asks_for_batching() {
    let repo = repo_with(
        "cannot_batch",
        onnx_transposing_model(&[-1, 4], &[4, -1]),
        "platform: \"onnxruntime_onnx\"\nmax_batch_size: 8\n",
    );

    let error = start(repo, true)
        .await
        .err()
        .expect("a model without a batch dimension on every output must not load");

    assert!(error.contains("failed to load"), "{error}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_size_fixed_by_the_config_is_enforced_on_requests() {
    let config = listed(&[2, -1], ("doubled", &[2, -1]), "");
    let repo = repo_with("narrowed", onnx_doubling_model_shaped(&[-1, -1]), &config);
    let server = start(repo, true).await.unwrap();

    let fits = http(&server, "POST", "/v2/models/m/infer", &body(&[2, 4])).await;
    let other = http(&server, "POST", "/v2/models/m/infer", &body(&[3, 4])).await;

    assert_eq!(fits.0, 200, "{}", fits.1);
    assert_eq!(other.0, 400, "{}", other.1);
    let triton = "unexpected shape for input 'x' for model 'm'. Expected [2,-1], got [3,4].";
    assert!(other.1.contains(triton), "{}", other.1);
    server.shutdown().await;
}
