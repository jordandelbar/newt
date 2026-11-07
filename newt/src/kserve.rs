use crate::model::Model;
use axum::http::StatusCode;

use crate::{
    AppState,
    engine::{InferError, Tensor, submit},
    kserve::response::TensorMetadata,
    model::TensorInfo,
};

mod request;
mod response;

use request::WireRequest;
use response::{ErrorBody, ModelMetadata, ServerMetadata};

pub(crate) async fn ready(
    axum::extract::State(state): axum::extract::State<AppState>,
) -> StatusCode {
    if state.models.all_ready() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

pub(crate) async fn live() -> StatusCode {
    StatusCode::OK
}

pub(crate) async fn server_metadata() -> axum::Json<ServerMetadata> {
    let server_metadata = ServerMetadata {
        name: crate::SERVER_NAME.to_string(),
        version: crate::SERVER_VERSION.to_string(),
        extensions: crate::EXTENSIONS.iter().map(|e| e.to_string()).collect(),
    };
    axum::Json(server_metadata)
}

pub(crate) async fn model_metadata(
    axum::extract::State(state): axum::extract::State<AppState>,
    axum::extract::Path(name): axum::extract::Path<String>,
) -> Result<axum::Json<ModelMetadata>, InferError> {
    let model = state.models.find(&name)?;
    let info = model.ready_info()?;
    Ok(axum::Json(ModelMetadata {
        name: model.name.clone(),
        versions: vec![model.version.to_string()],
        platform: model.platform.to_string(),
        inputs: vec![TensorMetadata::from(&info.input)],
        outputs: vec![TensorMetadata::from(&info.output)],
    }))
}

pub(crate) async fn model_ready(
    state: axum::extract::State<AppState>,
    axum::extract::Path(name): axum::extract::Path<String>,
) -> Result<StatusCode, InferError> {
    let model = state.models.find(&name)?;
    if model.ready_info().is_ok() {
        Ok(StatusCode::OK)
    } else {
        Ok(StatusCode::SERVICE_UNAVAILABLE)
    }
}

struct InferRequest {
    id: Option<String>,
    image: Tensor,
    encoding: Encoding,
}

enum Encoding {
    Json,
    Binary,
}

impl Encoding {
    fn encode(
        self,
        model: &Model,
        id: Option<String>,
        logits: Vec<f32>,
        output: &TensorInfo,
    ) -> response::InferResponse {
        let body = |data: Option<Vec<f32>>,
                    parameters: Option<response::OutputTensorParameters>| {
            response::ModelInferResponse {
                model_name: model.name.clone(),
                model_version: model.version.to_string(),
                id,
                outputs: vec![response::InferOutputTensor {
                    name: output.name.clone(),
                    shape: output.item_shape(),
                    datatype: output.datatype.clone(),
                    data,
                    parameters,
                }],
            }
        };
        match self {
            Encoding::Json => response::InferResponse::Json(body(Some(logits), None)),
            Encoding::Binary => {
                let bytes: Vec<u8> = logits.iter().flat_map(|f| f.to_le_bytes()).collect();
                let parameters = response::OutputTensorParameters {
                    binary_data_size: bytes.len(),
                };
                response::InferResponse::Binary(body(None, Some(parameters)), bytes)
            }
        }
    }
}

impl axum::response::IntoResponse for InferError {
    fn into_response(self) -> axum::response::Response {
        let error = self.to_string();
        let status = match self {
            InferError::BadRequest(_) => StatusCode::BAD_REQUEST,
            InferError::UnknownModel(_) => StatusCode::NOT_FOUND,
            InferError::QueueFull => StatusCode::TOO_MANY_REQUESTS,
            InferError::WorkerUnavailable => StatusCode::SERVICE_UNAVAILABLE,
            InferError::Timeout => StatusCode::GATEWAY_TIMEOUT,
            InferError::Worker(_) => StatusCode::INTERNAL_SERVER_ERROR,
            InferError::ModelNotReady(_) | InferError::ModelFailed { .. } => {
                StatusCode::SERVICE_UNAVAILABLE
            }
        };
        (status, axum::Json(ErrorBody { error })).into_response()
    }
}

pub(crate) async fn model_infer(
    axum::extract::State(app_state): axum::extract::State<AppState>,
    axum::extract::Path(name): axum::extract::Path<String>,
    headers: axum::http::HeaderMap,
    body: axum::body::Bytes,
) -> Result<response::InferResponse, InferError> {
    let model = app_state.models.find(&name)?;
    let info = model.ready_info()?;
    let request = InferRequest::from_wire(WireRequest::parse(&headers, body)?, info)?;
    let logits = submit(&model.job_tx, request.image).await?;
    Ok(request
        .encoding
        .encode(&model, request.id, logits, &info.output))
}

pub(crate) fn single_input<T>(inputs: Vec<T>) -> Result<T, InferError> {
    if inputs.len() != 1 {
        return Err(InferError::BadRequest(
            "expected exactly one input".to_string(),
        ));
    }
    Ok(inputs.into_iter().next().unwrap())
}

pub(crate) async fn repository_index(
    axum::extract::State(state): axum::extract::State<AppState>,
) -> Result<axum::Json<Vec<crate::models::IndexEntry>>, InferError> {
    state
        .models
        .index()
        .map(axum::Json)
        .map_err(InferError::Worker)
}

pub(crate) async fn repository_load(
    axum::extract::State(state): axum::extract::State<AppState>,
    axum::extract::Path(name): axum::extract::Path<String>,
) -> Result<StatusCode, InferError> {
    state
        .models
        .load(&name)
        .await
        .map_err(InferError::BadRequest)?;
    Ok(StatusCode::OK)
}

pub(crate) async fn repository_unload(
    axum::extract::State(state): axum::extract::State<AppState>,
    axum::extract::Path(name): axum::extract::Path<String>,
) -> Result<StatusCode, InferError> {
    state
        .models
        .unload(&name)
        .await
        .map_err(InferError::BadRequest)?;
    Ok(StatusCode::OK)
}

pub(crate) fn check_input(
    expected: &TensorInfo,
    name: &str,
    datatype: &str,
    shape: &[i64],
) -> Result<(), InferError> {
    if name != expected.name {
        return Err(InferError::BadRequest(format!(
            "wrong name. expected {}",
            expected.name
        )));
    }
    if datatype != expected.datatype {
        return Err(InferError::BadRequest(format!(
            "expected datatype {}, got {datatype}",
            expected.datatype
        )));
    }
    if shape != expected.item_shape() {
        return Err(InferError::BadRequest(format!(
            "wrong shape, expected {:?}",
            expected.item_shape()
        )));
    }
    Ok(())
}

pub(crate) fn decode_image(expected: &TensorInfo, raw: &[u8]) -> Result<Tensor, InferError> {
    let image_bytes = 4 * expected.item_len();
    if raw.len() != image_bytes {
        return Err(InferError::BadRequest(format!(
            "expected {image_bytes} bytes, got {}",
            raw.len()
        )));
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

#[cfg(test)]
mod tests {

    mod kserve_v2 {

        use crate::test_support::{exchange, exchange_bytes, exchange_state, split, state};
        use tokio::sync::mpsc;

        async fn get(path: &str) -> (u16, Option<serde_json::Value>) {
            get_ready(path, false).await
        }

        async fn get_ready(path: &str, ready: bool) -> (u16, Option<serde_json::Value>) {
            let (sender, _jobs) = mpsc::channel(1);
            let raw = exchange_state("GET", path, &[], b"", state(sender, ready)).await;
            split(&String::from_utf8_lossy(&raw))
        }

        #[tokio::test]
        async fn live_answers_200_even_before_the_model_loads() {
            assert_eq!(get_ready("/v2/health/live", false).await.0, 200);
        }

        #[tokio::test]
        async fn ready_follows_the_model_flag() {
            assert_eq!(
                get_ready("/v2/health/ready", false).await.0,
                503,
                "ready before model load"
            );
            assert_eq!(
                get_ready("/v2/health/ready", true).await.0,
                200,
                "not ready after model load"
            );
        }

        #[tokio::test]
        async fn server_metadata_has_name_version_and_extensions() {
            let (status, body) = get("/v2").await;
            assert_eq!(status, 200);
            let body = body.expect("GET /v2 must return JSON");
            assert!(
                body["name"].as_str().is_some_and(|s| !s.is_empty()),
                "{body}"
            );
            assert!(
                body["version"].as_str().is_some_and(|s| !s.is_empty()),
                "{body}"
            );
            assert!(
                body["extensions"].is_array(),
                "extensions must be an array: {body}"
            );
        }

        #[tokio::test]
        async fn model_metadata_describes_image_classifier() {
            let (status, body) = get_ready("/v2/models/image_classifier", true).await;
            assert_eq!(status, 200);
            let body = body.expect("model metadata must be JSON");
            assert_eq!(body["name"], "image_classifier", "{body}");
            assert!(
                body["versions"]
                    .as_array()
                    .is_some_and(|v| v.contains(&"1".into())),
                "{body}"
            );
            assert!(body["platform"].is_string(), "{body}");
            let tensor = |side: &str| {
                body[side]
                    .as_array()
                    .and_then(|a| a.first())
                    .cloned()
                    .unwrap_or_default()
            };
            let (input, output) = (tensor("inputs"), tensor("outputs"));
            assert_eq!(input["name"], "image");
            assert_eq!(input["datatype"], "FP32");
            assert_eq!(input["shape"], serde_json::json!([-1, 3, 224, 224]));
            assert_eq!(output["name"], "logits");
            assert_eq!(output["datatype"], "FP32");
            assert_eq!(output["shape"], serde_json::json!([-1, 1000]));
        }

        #[tokio::test]
        async fn model_metadata_reports_the_loaded_signature_not_constants() {
            let mut info = crate::test_support::resnet_info();
            info.input.name = "pixels".to_string();
            info.output.shape = vec![-1, 10];
            let (sender, _jobs) = mpsc::channel(1);
            let app_state =
                crate::test_support::single_model_state(sender, std::sync::OnceLock::from(info));
            let raw =
                exchange_state("GET", "/v2/models/image_classifier", &[], b"", app_state).await;
            let (status, body) = split(&String::from_utf8_lossy(&raw));
            assert_eq!(status, 200);
            let body = body.unwrap();
            assert_eq!(body["inputs"][0]["name"], "pixels", "{body}");
            assert_eq!(
                body["outputs"][0]["shape"],
                serde_json::json!([-1, 10]),
                "{body}"
            );
        }

        #[tokio::test]
        async fn model_metadata_before_load_is_503_with_an_error_body() {
            let (status, body) = get_ready("/v2/models/image_classifier", false).await;
            assert_eq!(status, 503);
            let error = body.and_then(|b| b["error"].as_str().map(str::to_owned));
            assert!(
                error.is_some_and(|e| e.contains("not ready")),
                "missing 'not ready' error body"
            );
        }

        #[tokio::test]
        async fn model_ready_follows_the_flag_for_the_known_model() {
            assert_eq!(
                get_ready("/v2/models/image_classifier/ready", false)
                    .await
                    .0,
                503
            );
            assert_eq!(
                get_ready("/v2/models/image_classifier/ready", true).await.0,
                200
            );
        }

        #[tokio::test]
        async fn unknown_model_gets_a_4xx_with_an_error_body() {
            for path in ["/v2/models/typo_model", "/v2/models/typo_model/ready"] {
                let (status, body) = get_ready(path, true).await;
                assert!((400..500).contains(&status), "{path}: got {status}");
                let error = body.and_then(|b| b["error"].as_str().map(str::to_owned));
                assert!(
                    error.is_some_and(|e| !e.is_empty()),
                    "{path}: missing {{\"error\"}} body"
                );
            }
        }

        const IMAGE: usize = 3 * 224 * 224;
        const INFER: &str = "/v2/models/image_classifier/infer";

        fn body(
            id: Option<&str>,
            name: &str,
            datatype: &str,
            shape: &str,
            floats: usize,
        ) -> String {
            let data = vec!["0"; floats].join(",");
            let id = id.map(|i| format!("\"id\":\"{i}\",")).unwrap_or_default();
            format!(
                "{{{id}\"inputs\":[{{\"name\":\"{name}\",\"shape\":{shape},\"datatype\":\"{datatype}\",\"data\":[{data}]}}]}}"
            )
        }

        fn valid(id: Option<&str>) -> String {
            body(id, "image", "FP32", "[1,3,224,224]", IMAGE)
        }

        fn answer_one(mut jobs: mpsc::Receiver<crate::engine::Job>) -> tokio::task::JoinHandle<()> {
            tokio::spawn(async move {
                let job = jobs.recv().await.expect("valid request was not queued");
                assert_eq!(job.tensor.len(), IMAGE);
                job.reply
                    .send(Ok((0..1000).map(|i| i as f32).collect()))
                    .unwrap();
            })
        }

        #[tokio::test]
        async fn infer_returns_logits_and_echoes_the_id() {
            let (sender, jobs) = mpsc::channel(1);
            let worker = answer_one(jobs);
            let (status, body) =
                split(&exchange("POST", INFER, &valid(Some("req-42")), sender).await);
            worker.await.unwrap();
            assert_eq!(status, 200);
            let body = body.expect("infer must return JSON");
            assert_eq!(body["model_name"], "image_classifier", "{body}");
            assert_eq!(body["model_version"], "1", "{body}");
            assert_eq!(body["id"], "req-42", "{body}");
            let output = &body["outputs"][0];
            assert_eq!(output["name"], "logits");
            assert_eq!(output["datatype"], "FP32");
            assert_eq!(output["shape"], serde_json::json!([1, 1000]));
            let data = output["data"].as_array().expect("data must be an array");
            assert_eq!(data.len(), 1000);
            assert_eq!(data[999], 999.0);
        }

        #[tokio::test]
        async fn infer_without_id_omits_the_key() {
            let (sender, jobs) = mpsc::channel(1);
            let worker = answer_one(jobs);
            let (status, body) = split(&exchange("POST", INFER, &valid(None), sender).await);
            worker.await.unwrap();
            assert_eq!(status, 200);
            let body = body.unwrap();
            assert!(
                body.get("id").is_none(),
                "id must be omitted, not null: {body}"
            );
        }

        #[tokio::test]
        async fn malformed_v2_requests_get_400_with_error_and_never_queue() {
            let two_inputs = valid(None).replacen(
                "\"inputs\":[",
                "\"inputs\":[{\"name\":\"extra\",\"shape\":[1],\"datatype\":\"FP32\",\"data\":[0]},",
                1,
            );
            let cases = [
                (
                    "wrong input name",
                    body(None, "picture", "FP32", "[1,3,224,224]", IMAGE),
                ),
                (
                    "wrong datatype",
                    body(None, "image", "FP16", "[1,3,224,224]", IMAGE),
                ),
                (
                    "batch of two",
                    body(None, "image", "FP32", "[2,3,224,224]", 2 * IMAGE),
                ),
                (
                    "wrong shape",
                    body(None, "image", "FP32", "[1,224,224,3]", IMAGE),
                ),
                (
                    "data shorter than shape",
                    body(None, "image", "FP32", "[1,3,224,224]", IMAGE - 1),
                ),
                ("two inputs", two_inputs),
                ("no inputs", "{\"inputs\":[]}".to_string()),
            ];
            for (case, request) in cases {
                let (sender, mut jobs) = mpsc::channel(1);
                let (status, body) = split(&exchange("POST", INFER, &request, sender).await);
                assert_eq!(status, 400, "{case}");
                let error = body.and_then(|b| b["error"].as_str().map(str::to_owned));
                assert!(
                    error.is_some_and(|e| !e.is_empty()),
                    "{case}: missing {{\"error\"}} body"
                );
                assert!(
                    jobs.recv().await.is_none(),
                    "{case}: invalid request was queued"
                );
            }
        }

        #[tokio::test]
        async fn infer_on_unknown_model_is_404_with_error() {
            let (sender, mut jobs) = mpsc::channel(1);
            let (status, body) =
                split(&exchange("POST", "/v2/models/typo_model/infer", &valid(None), sender).await);
            assert_eq!(status, 404);
            assert!(body.is_some_and(|b| b["error"].is_string()));
            assert!(
                jobs.recv().await.is_none(),
                "unknown model request was queued"
            );
        }

        #[tokio::test]
        async fn admission_failures_keep_their_status_with_an_error_body() {
            // 429: queue of one, already full.
            let (sender, _jobs) = mpsc::channel(1);
            let (reply, _rx) = tokio::sync::oneshot::channel();
            let now = std::time::Instant::now();
            sender
                .try_send(crate::engine::Job {
                    reply,
                    tensor: vec![],
                    deadline: now + std::time::Duration::from_secs(30),
                    admission_timestamp: now,
                })
                .unwrap();
            let (status, body) = split(&exchange("POST", INFER, &valid(None), sender).await);
            assert_eq!(status, 429);
            assert!(
                body.is_some_and(|b| b["error"].is_string()),
                "429 needs an error body"
            );

            // 503: queue closed.
            let (sender, jobs) = mpsc::channel(1);
            drop(jobs);
            let (status, body) = split(&exchange("POST", INFER, &valid(None), sender).await);
            assert_eq!(status, 503);
            assert!(
                body.is_some_and(|b| b["error"].is_string()),
                "503 needs an error body"
            );
        }

        // Ported from the retired /infer tests (http_handler.rs, http_router.rs).

        fn job_with(value: f32) -> String {
            let data = std::iter::once(value.to_string())
                .chain(std::iter::repeat_n("0".to_string(), IMAGE - 1))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "{{\"inputs\":[{{\"name\":\"image\",\"shape\":[1,3,224,224],\"datatype\":\"FP32\",\"data\":[{data}]}}]}}"
            )
        }

        fn error_of(body: Option<serde_json::Value>) -> String {
            body.and_then(|b| b["error"].as_str().map(str::to_owned))
                .unwrap_or_default()
        }

        #[tokio::test]
        async fn concurrent_requests_each_get_their_own_reply() {
            let (sender, mut jobs) = mpsc::channel::<crate::engine::Job>(2);
            let worker = tokio::spawn(async move {
                let first = jobs.recv().await.unwrap();
                let second = jobs.recv().await.unwrap();
                // Answer in reverse order: routing must follow the job, not arrival.
                for job in [second, first] {
                    let tag = job.tensor[0] + 100.0;
                    job.reply.send(Ok(vec![tag; 1000])).unwrap();
                }
            });
            let (one, two) = (job_with(1.0), job_with(2.0));
            let (a, b) = tokio::join!(
                exchange("POST", INFER, &one, sender.clone()),
                exchange("POST", INFER, &two, sender),
            );
            worker.await.unwrap();
            let first_score = |r: &str| {
                split(r).1.unwrap()["outputs"][0]["data"][0]
                    .as_f64()
                    .unwrap()
            };
            assert_eq!(first_score(&a), 101.0);
            assert_eq!(first_score(&b), 102.0);
        }

        #[tokio::test]
        async fn worker_error_is_500_with_its_message() {
            let (sender, mut jobs) = mpsc::channel::<crate::engine::Job>(1);
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply.send(Err("inference failed".to_string())).unwrap();
            });
            let (status, body) = split(&exchange("POST", INFER, &valid(None), sender).await);
            worker.await.unwrap();
            assert_eq!(status, 500);
            assert_eq!(error_of(body), "inference failed");
        }

        #[tokio::test]
        async fn dropped_reply_sender_is_503() {
            let (sender, mut jobs) = mpsc::channel::<crate::engine::Job>(1);
            let worker = tokio::spawn(async move {
                drop(jobs.recv().await.unwrap());
            });
            let (status, body) = split(&exchange("POST", INFER, &valid(None), sender).await);
            worker.await.unwrap();
            assert_eq!(status, 503);
            assert!(!error_of(body).is_empty());
        }

        #[tokio::test]
        async fn stalled_worker_is_504_and_the_reply_receiver_is_dropped() {
            let (sender, mut jobs) = mpsc::channel::<crate::engine::Job>(1);
            // Hold the job without answering, as a stalled worker would.
            let worker = tokio::spawn(async move { jobs.recv().await.unwrap() });
            let (status, body) = split(&exchange("POST", INFER, &valid(None), sender).await);
            let job = worker.await.unwrap();
            assert_eq!(status, 504);
            assert!(!error_of(body).is_empty());
            assert!(
                std::time::Instant::now() >= job.deadline,
                "timed out before the deadline"
            );
            assert!(job.reply.is_closed(), "timed-out receiver must be dropped");
        }

        #[tokio::test]
        async fn unparseable_bodies_and_wrong_methods_never_queue() {
            for (method, body, expected) in [
                ("POST", "{", 400),
                ("POST", "{\"inputs\":\"wrong type\"}", 400),
                ("GET", "", 405),
            ] {
                let (sender, mut jobs) = mpsc::channel(1);
                let (status, json) = split(&exchange(method, INFER, body, sender).await);
                assert_eq!(status, expected, "{method} {body}");
                if method == "POST" {
                    assert!(
                        !error_of(json).is_empty(),
                        "{body}: parse errors need an error body"
                    );
                }
                assert!(jobs.recv().await.is_none(), "{method} {body}: was queued");
            }
        }

        // Binary tensor extension, request side.

        const HEADER: &str = "Inference-Header-Content-Length";

        // JSON header announcing `size` binary bytes, followed by `raw`.
        fn binary_body(size: usize, raw: &[u8], with_data: bool) -> (String, Vec<u8>) {
            let data = if with_data {
                format!(",\"data\":[{}]", vec!["0"; IMAGE].join(","))
            } else {
                String::new()
            };
            let json = format!(
                "{{\"id\":\"bin-1\",\"inputs\":[{{\"name\":\"image\",\"shape\":[1,3,224,224],\"datatype\":\"FP32\",\"parameters\":{{\"binary_data_size\":{size}}}{data}}}]}}"
            );
            let mut body = json.clone().into_bytes();
            body.extend_from_slice(raw);
            (json.len().to_string(), body)
        }

        fn image_bytes() -> Vec<u8> {
            // Distinct first and last values catch offset and byte-order mistakes.
            let mut floats = vec![0.0f32; IMAGE];
            floats[0] = 1.5;
            floats[IMAGE - 1] = -7.25;
            floats.iter().flat_map(|f| f.to_le_bytes()).collect()
        }

        #[tokio::test]
        async fn binary_input_is_decoded_little_endian_in_order() {
            let (sender, mut jobs) = mpsc::channel::<crate::engine::Job>(1);
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.expect("binary request was not queued");
                assert_eq!(job.tensor.len(), IMAGE);
                assert_eq!(
                    job.tensor[0], 1.5,
                    "first float wrong: offset or byte order"
                );
                assert_eq!(job.tensor[IMAGE - 1], -7.25, "last float wrong");
                job.reply.send(Ok(vec![0.5; 1000])).unwrap();
            });
            let raw = image_bytes();
            let (length, body) = binary_body(raw.len(), &raw, false);
            // tritonclient sends no Content-Type on binary requests.
            let response = exchange_bytes("POST", INFER, &[(HEADER, &length)], &body, sender).await;
            worker.await.unwrap();
            let (status, json) = split(&String::from_utf8_lossy(&response));
            assert_eq!(status, 200);
            assert_eq!(json.unwrap()["id"], "bin-1");
        }

        #[tokio::test]
        async fn inconsistent_binary_requests_get_400_and_never_queue() {
            let raw = image_bytes();
            let (_, good_body) = binary_body(raw.len(), &raw, false);
            let (short_length, short_body) = binary_body(raw.len(), &raw[..raw.len() - 4], false);
            let (both_length, both_body) = binary_body(raw.len(), &raw, true);
            let (wrong_size_length, wrong_size_body) =
                binary_body(raw.len() - 4, &raw[..raw.len() - 4], false);
            let mut trailing = valid(None).into_bytes();
            let trailing_length = trailing.len().to_string();
            trailing.extend_from_slice(&[0, 0, 0, 0]);
            let too_long = (good_body.len() + 1).to_string();
            let cases: [(&str, String, &[u8]); 6] = [
                ("header past the body", too_long, &good_body),
                ("header not a number", "abc".to_string(), &good_body),
                ("fewer bytes than announced", short_length, &short_body),
                ("data and binary together", both_length, &both_body),
                (
                    "announced size is not one image",
                    wrong_size_length,
                    &wrong_size_body,
                ),
                (
                    "JSON data plus unannounced bytes",
                    trailing_length,
                    &trailing,
                ),
            ];
            for (case, length, body) in cases {
                let (sender, mut jobs) = mpsc::channel(1);
                let response =
                    exchange_bytes("POST", INFER, &[(HEADER, &length)], body, sender).await;
                let (status, json) = split(&String::from_utf8_lossy(&response));
                assert_eq!(status, 400, "{case}");
                assert!(!error_of(json).is_empty(), "{case}: missing error body");
                assert!(jobs.recv().await.is_none(), "{case}: was queued");
            }
        }

        // Split a raw HTTP response into (lowercased head, body bytes).
        fn head_and_body(response: &[u8]) -> (String, Vec<u8>) {
            let end = response
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .expect("no end of headers");
            let head = String::from_utf8_lossy(&response[..end]).to_lowercase();
            (head, response[end + 4..].to_vec())
        }

        fn header_value(head: &str, name: &str) -> Option<String> {
            head.lines()
                .find_map(|l| l.strip_prefix(&format!("{name}: ")).map(str::to_string))
        }

        // A valid JSON request with `extra` fields (e.g. `"parameters":{..},`) prepended.
        fn valid_with(extra: &str) -> String {
            format!("{{{extra}{}", &valid(None)[1..])
        }

        async fn infer_raw(body: &str) -> (String, Vec<u8>) {
            let (sender, jobs) = mpsc::channel(1);
            let worker = answer_one(jobs);
            // exchange() decodes the body as UTF-8; raw floats need exchange_bytes.
            let headers = [("Content-Type", "application/json")];
            let response = exchange_bytes("POST", INFER, &headers, body.as_bytes(), sender).await;
            worker.await.unwrap();
            head_and_body(&response)
        }

        // Binary answer: JSON header of the announced length, then 1000 LE floats.
        fn assert_binary_logits(head: &str, body: &[u8]) {
            assert!(head.starts_with("http/1.1 200"), "{head}");
            assert_eq!(
                header_value(head, "content-type").as_deref(),
                Some("application/octet-stream"),
                "{head}"
            );
            let length: usize = header_value(head, "inference-header-content-length")
                .expect("binary response must carry Inference-Header-Content-Length")
                .parse()
                .unwrap();
            assert_eq!(body.len(), length + 4000, "JSON header + 4000 raw bytes");
            let json: serde_json::Value = serde_json::from_slice(&body[..length])
                .expect("header length must cover exactly the JSON");
            let output = &json["outputs"][0];
            assert_eq!(output["name"], "logits", "{json}");
            assert_eq!(output["parameters"]["binary_data_size"], 4000, "{json}");
            assert!(
                output.get("data").is_none(),
                "no data next to binary: {json}"
            );
            let floats: Vec<f32> = body[length..]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            assert_eq!(floats[0], 0.0);
            assert_eq!(floats[1], 1.0, "byte order or offset wrong");
            assert_eq!(floats[999], 999.0);
        }

        #[tokio::test]
        async fn binary_data_output_returns_raw_logits_after_the_json() {
            let (head, body) =
                infer_raw(&valid_with("\"parameters\":{\"binary_data_output\":true},")).await;
            assert_binary_logits(&head, &body);
        }

        #[tokio::test]
        async fn per_output_binary_data_returns_raw_logits() {
            let extra =
                "\"outputs\":[{\"name\":\"logits\",\"parameters\":{\"binary_data\":true}}],";
            let (head, body) = infer_raw(&valid_with(extra)).await;
            assert_binary_logits(&head, &body);
        }

        #[tokio::test]
        async fn binary_false_or_other_output_stays_json() {
            for extra in [
                "\"parameters\":{\"binary_data_output\":false},",
                "\"outputs\":[{\"name\":\"logits\",\"parameters\":{\"binary_data\":false}}],",
                "\"outputs\":[{\"name\":\"logits\"}],",
            ] {
                let (head, body) = infer_raw(&valid_with(extra)).await;
                assert!(
                    header_value(&head, "inference-header-content-length").is_none(),
                    "{extra}: {head}"
                );
                let json: serde_json::Value = serde_json::from_slice(&body).expect(extra);
                assert_eq!(
                    json["outputs"][0]["data"].as_array().map(Vec::len),
                    Some(1000),
                    "{extra}"
                );
            }
        }

        #[tokio::test]
        async fn server_metadata_advertises_binary_tensor_data() {
            let (_, body) = get("/v2").await;
            let body = body.unwrap();
            assert!(
                body["extensions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|e| e == "binary_tensor_data"),
                "{body}"
            );
        }
    }

    mod multi_model {

        use crate::test_support::{exchange_state, split};
        use tokio::sync::mpsc;

        fn model(
            name: &str,
            input: &str,
            version: u64,
            sender: mpsc::Sender<crate::engine::Job>,
        ) -> crate::model::Model {
            let mut info = crate::test_support::resnet_info();
            info.input.name = input.to_string();
            crate::model::Model {
                name: name.to_string(),
                job_tx: sender,
                info: std::sync::Arc::new(std::sync::OnceLock::from(Ok(info))),
                version,
                platform: "tensorrt_plan".to_string(),
            }
        }

        fn state(models: Vec<crate::model::Model>) -> crate::AppState {
            crate::AppState {
                models: std::sync::Arc::new(crate::models::Models::with_running(models)),
            }
        }

        fn body(input: &str) -> Vec<u8> {
            let data = vec!["0"; 3 * 224 * 224].join(",");
            format!(r#"{{"inputs":[{{"name":"{input}","shape":[1,3,224,224],"datatype":"FP32","data":[{data}]}}]}}"#)
                .into_bytes()
        }

        #[tokio::test]
        async fn each_model_gets_its_own_requests_and_answers_as_itself() {
            let (a_tx, mut a_jobs) = mpsc::channel(4);
            let (b_tx, mut b_jobs) = mpsc::channel(4);
            let app = state(vec![
                model("resnet", "image", 1, a_tx),
                model("mobilenet", "input", 3, b_tx),
            ]);

            let worker = tokio::spawn(async move {
                let job = b_jobs
                    .recv()
                    .await
                    .expect("mobilenet request did not reach mobilenet's queue");
                job.reply.send(Ok(vec![0.5; 1000])).unwrap();
                assert!(
                    a_jobs.try_recv().is_err(),
                    "resnet's queue received mobilenet's request"
                );
            });
            let raw = exchange_state(
                "POST",
                "/v2/models/mobilenet/infer",
                &[],
                &body("input"),
                app,
            )
            .await;
            worker.await.unwrap();
            let (status, body) = split(&String::from_utf8_lossy(&raw));
            assert_eq!(status, 200);
            let body = body.unwrap();
            assert_eq!(body["model_name"], "mobilenet", "{body}");
            assert_eq!(body["model_version"], "3", "{body}");
        }

        #[tokio::test]
        async fn metadata_is_per_model() {
            let (a_tx, _a) = mpsc::channel(1);
            let (b_tx, _b) = mpsc::channel(1);
            let app = state(vec![
                model("resnet", "image", 1, a_tx),
                model("mobilenet", "input", 3, b_tx),
            ]);
            let raw = exchange_state("GET", "/v2/models/mobilenet", &[], b"", app.clone()).await;
            let (status, body) = split(&String::from_utf8_lossy(&raw));
            assert_eq!(status, 200);
            let body = body.unwrap();
            assert_eq!(body["name"], "mobilenet");
            assert_eq!(body["versions"], serde_json::json!(["3"]));
            assert_eq!(body["platform"], "tensorrt_plan");
            assert_eq!(body["inputs"][0]["name"], "input");

            let raw = exchange_state("GET", "/v2/models/resnet", &[], b"", app).await;
            assert_eq!(
                split(&String::from_utf8_lossy(&raw)).1.unwrap()["inputs"][0]["name"],
                "image"
            );
        }

        #[tokio::test]
        async fn unknown_model_is_404_and_readiness_is_per_model() {
            let (a_tx, _a) = mpsc::channel(1);
            let (b_tx, _b) = mpsc::channel(1);
            let mut loading = model("mobilenet", "input", 1, b_tx);
            loading.info = std::sync::Arc::new(std::sync::OnceLock::new());
            let app = state(vec![model("resnet", "image", 1, a_tx), loading]);

            let status = |raw: Vec<u8>| split(&String::from_utf8_lossy(&raw)).0;
            assert_eq!(
                status(exchange_state("GET", "/v2/models/nope/ready", &[], b"", app.clone()).await),
                404
            );
            assert_eq!(
                status(
                    exchange_state("GET", "/v2/models/resnet/ready", &[], b"", app.clone()).await
                ),
                200
            );
            assert_eq!(
                status(
                    exchange_state("GET", "/v2/models/mobilenet/ready", &[], b"", app.clone())
                        .await
                ),
                503
            );
            assert_eq!(
                status(exchange_state("GET", "/v2/health/ready", &[], b"", app).await),
                503,
                "a model still loading keeps the server unready"
            );
        }

        #[tokio::test]
        async fn a_failed_model_reports_why_and_does_not_block_readiness() {
            let (a_tx, _a) = mpsc::channel(1);
            let (b_tx, _b) = mpsc::channel(1);
            let mut broken = model("mobilenet", "input", 1, b_tx);
            broken.info = std::sync::Arc::new(std::sync::OnceLock::from(Err(
                "no engine for compute capability 8.9".to_string(),
            )));
            let app = state(vec![model("resnet", "image", 1, a_tx), broken]);

            let get = |path: &'static str, app: crate::AppState| async move {
                split(&String::from_utf8_lossy(
                    &exchange_state("GET", path, &[], b"", app).await,
                ))
            };
            assert_eq!(get("/v2/models/mobilenet/ready", app.clone()).await.0, 503);
            let (status, body) = get("/v2/models/mobilenet", app.clone()).await;
            assert_eq!(status, 503);
            assert!(
                body.unwrap()
                    .to_string()
                    .contains("no engine for compute capability"),
                "metadata should say why"
            );
            assert_eq!(get("/v2/models/resnet/ready", app.clone()).await.0, 200);
            assert_eq!(
                get("/v2/health/ready", app).await.0,
                200,
                "a settled failure must not keep the server unready"
            );
        }
    }

    mod model_driven {

        use crate::grpc::Service;
        use crate::grpc::proto::{
            self, grpc_inference_service_client::GrpcInferenceServiceClient,
            grpc_inference_service_server::GrpcInferenceServiceServer,
        };
        use crate::test_support::{exchange_state, split};
        use tokio::sync::mpsc;

        const PIXELS: usize = 784;
        const CLASSES: usize = 10;
        const INFER: &str = "/v2/models/image_classifier/infer";

        fn mnist() -> crate::model::ModelInfo {
            let tensor = |name: &str, shape: &[i64]| crate::model::TensorInfo {
                name: name.to_string(),
                datatype: "FP32".to_string(),
                shape: shape.to_vec(),
            };
            crate::model::ModelInfo {
                input: tensor("pixels", &[-1, PIXELS as i64]),
                output: tensor("probs", &[-1, CLASSES as i64]),
            }
        }

        fn state(sender: mpsc::Sender<crate::engine::Job>) -> crate::AppState {
            crate::test_support::single_model_state(sender, std::sync::OnceLock::from(mnist()))
        }

        // Fake worker: one job of PIXELS floats, answered with CLASSES scores.
        fn answer_one(mut jobs: mpsc::Receiver<crate::engine::Job>) -> tokio::task::JoinHandle<()> {
            tokio::spawn(async move {
                let job = jobs.recv().await.expect("valid request was not queued");
                assert_eq!(job.tensor.len(), PIXELS);
                job.reply
                    .send(Ok((0..CLASSES).map(|i| i as f32).collect()))
                    .unwrap();
            })
        }

        fn json_body(name: &str, shape: &str, floats: usize, extra: &str) -> String {
            let data = vec!["0"; floats].join(",");
            format!(
                "{{{extra}\"inputs\":[{{\"name\":\"{name}\",\"shape\":{shape},\"datatype\":\"FP32\",\"data\":[{data}]}}]}}"
            )
        }

        async fn post(
            body: &[u8],
            headers: &[(&str, &str)],
            sender: mpsc::Sender<crate::engine::Job>,
        ) -> Vec<u8> {
            exchange_state("POST", INFER, headers, body, state(sender)).await
        }

        #[tokio::test]
        async fn rest_json_infer_follows_the_model() {
            let (sender, jobs) = mpsc::channel(1);
            let worker = answer_one(jobs);
            let body = json_body("pixels", "[1,784]", PIXELS, "");
            let raw = post(
                body.as_bytes(),
                &[("Content-Type", "application/json")],
                sender,
            )
            .await;
            worker.await.unwrap();
            let (status, json) = split(&String::from_utf8_lossy(&raw));
            assert_eq!(status, 200);
            let output = &json.unwrap()["outputs"][0];
            assert_eq!(output["name"], "probs", "{output}");
            assert_eq!(output["shape"], serde_json::json!([1, CLASSES]), "{output}");
            assert_eq!(
                output["data"].as_array().map(Vec::len),
                Some(CLASSES),
                "{output}"
            );
        }

        #[tokio::test]
        async fn rest_rejects_resnet_requests_for_another_model() {
            let resnet = json_body("image", "[1,3,224,224]", 3 * 224 * 224, "");
            let wrong_shape = json_body("pixels", "[1,3,224,224]", 3 * 224 * 224, "");
            let short = json_body("pixels", "[1,784]", PIXELS - 1, "");
            for (label, body) in [
                ("resnet", resnet),
                ("wrong shape", wrong_shape),
                ("short data", short),
            ] {
                let (sender, mut jobs) = mpsc::channel(1);
                let raw = post(
                    body.as_bytes(),
                    &[("Content-Type", "application/json")],
                    sender,
                )
                .await;
                let (status, _) = split(&String::from_utf8_lossy(&raw));
                assert_eq!(status, 400, "{label}");
                assert!(
                    jobs.try_recv().is_err(),
                    "{label}: an invalid request was queued"
                );
            }
        }

        #[tokio::test]
        async fn rest_binary_input_and_per_output_binary_use_the_model_names() {
            let (sender, jobs) = mpsc::channel(1);
            let worker = answer_one(jobs);
            let raw_input: Vec<u8> = vec![0.0f32; PIXELS]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect();
            let head = format!(
                "{{\"outputs\":[{{\"name\":\"probs\",\"parameters\":{{\"binary_data\":true}}}}],\
                 \"inputs\":[{{\"name\":\"pixels\",\"shape\":[1,784],\"datatype\":\"FP32\",\
                 \"parameters\":{{\"binary_data_size\":{}}}}}]}}",
                raw_input.len()
            );
            let mut body = head.clone().into_bytes();
            body.extend(&raw_input);
            let length = head.len().to_string();
            let raw = post(
                &body,
                &[("Inference-Header-Content-Length", &length)],
                sender,
            )
            .await;
            worker.await.unwrap();
            let text = String::from_utf8_lossy(&raw).to_lowercase();
            assert!(text.starts_with("http/1.1 200"), "{text}");
            assert!(
                text.contains("inference-header-content-length"),
                "probs was asked as binary: {text}"
            );
            assert!(
                raw.ends_with(&(CLASSES as f32 - 1.0).to_le_bytes()),
                "last raw float is the last score"
            );
        }

        async fn grpc_client(
            sender: mpsc::Sender<crate::engine::Job>,
        ) -> GrpcInferenceServiceClient<tonic::transport::Channel> {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let state = state(sender);
            tokio::spawn(async move {
                tonic::transport::Server::builder()
                    .add_service(GrpcInferenceServiceServer::new(Service { state }))
                    .serve_with_incoming(tonic::transport::server::TcpIncoming::from(listener))
                    .await
                    .unwrap();
            });
            GrpcInferenceServiceClient::connect(format!("http://{address}"))
                .await
                .unwrap()
        }

        fn grpc_request(name: &str, shape: Vec<i64>, floats: usize) -> proto::ModelInferRequest {
            proto::ModelInferRequest {
                model_name: "image_classifier".to_string(),
                inputs: vec![proto::model_infer_request::InferInputTensor {
                    name: name.to_string(),
                    datatype: "FP32".to_string(),
                    shape,
                    ..Default::default()
                }],
                raw_input_contents: vec![vec![0u8; 4 * floats]],
                ..Default::default()
            }
        }

        #[tokio::test]
        async fn grpc_infer_follows_the_model() {
            let (sender, jobs) = mpsc::channel(1);
            let worker = answer_one(jobs);
            let mut c = grpc_client(sender).await;
            let response = c
                .model_infer(grpc_request("pixels", vec![1, 784], PIXELS))
                .await
                .unwrap()
                .into_inner();
            worker.await.unwrap();
            assert_eq!(response.outputs[0].name, "probs");
            assert_eq!(response.outputs[0].shape, vec![1, CLASSES as i64]);
            assert_eq!(response.raw_output_contents[0].len(), 4 * CLASSES);
        }

        #[tokio::test]
        async fn grpc_rejects_resnet_requests_for_another_model() {
            let (sender, mut jobs) = mpsc::channel(1);
            let mut c = grpc_client(sender).await;
            for (label, request) in [
                (
                    "resnet",
                    grpc_request("image", vec![1, 3, 224, 224], 3 * 224 * 224),
                ),
                (
                    "short bytes",
                    grpc_request("pixels", vec![1, 784], PIXELS - 1),
                ),
            ] {
                let status = c.model_infer(request).await.expect_err(label);
                assert_eq!(
                    status.code(),
                    tonic::Code::InvalidArgument,
                    "{label}: {status:?}"
                );
            }
            assert!(jobs.try_recv().is_err(), "an invalid request was queued");
        }

        #[test]
        #[cfg(any(feature = "ort", feature = "tract"))]
        fn pack_and_split_follow_the_model() {
            let info = mnist();
            let (shape, packed) = crate::backend::pack_inputs(
                &info.input,
                vec![vec![1.0; PIXELS], vec![2.0; PIXELS]],
            )
            .unwrap();
            assert_eq!(
                shape,
                vec![2, PIXELS],
                "batch dim first, then the model's own dims"
            );
            assert_eq!(packed.len(), 2 * PIXELS);
            assert!(
                crate::backend::pack_inputs(&info.input, vec![vec![0.0; 3 * 224 * 224]]).is_err()
            );

            let outputs = crate::backend::split_outputs(
                &info.output,
                (0..2 * CLASSES).map(|i| i as f32).collect(),
                2,
            )
            .unwrap();
            assert_eq!(outputs.len(), 2);
            assert_eq!(outputs[1][0], CLASSES as f32);
            assert!(crate::backend::split_outputs(&info.output, vec![0.0; 2 * 1000], 2).is_err());
        }
    }
}
