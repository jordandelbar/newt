use axum::http::StatusCode;
use serde::{Serialize, de::DeserializeOwned};

use crate::{
    AppState,
    engine::{InferError, submit},
    tensor::{Element, Tensor},
};
use half::{bf16, f16};

mod request;
mod response;

use request::WireRequest;
use response::{Encoding, ErrorBody, ModelMetadata, ServerMetadata};

trait JsonElement: Element {
    type Json: DeserializeOwned + Serialize;
    fn from_json(value: Self::Json) -> Self;
    fn to_json(self) -> Self::Json;
    fn non_finite(self) -> Option<u128> {
        None
    }
}

fn non_finite_marker(value: f64) -> Option<u128> {
    if value.is_nan() {
        Some(response::NAN)
    } else if value == f64::INFINITY {
        Some(response::INFINITY)
    } else if value == f64::NEG_INFINITY {
        Some(response::NEG_INFINITY)
    } else {
        None
    }
}

macro_rules! json_element {
    ($($t:ty),*) => {
        $(impl JsonElement for $t {
            type Json = $t;
            fn from_json(value: $t) -> $t { value }
            fn to_json(self) -> $t { self }
        })*
    };
}

json_element!(bool, u8, u16, u32, u64, i8, i16, i32, i64);

macro_rules! json_float {
    ($($t:ty),*) => {
        $(impl JsonElement for $t {
            type Json = $t;
            fn from_json(value: $t) -> $t { value }
            fn to_json(self) -> $t { self }
            fn non_finite(self) -> Option<u128> { non_finite_marker(self as f64) }
        })*
    };
}

json_float!(f32, f64);

impl JsonElement for f16 {
    type Json = f64;

    fn from_json(value: f64) -> f16 {
        f16::from_f64(value)
    }

    fn to_json(self) -> f64 {
        self.to_f64()
    }

    fn non_finite(self) -> Option<u128> {
        non_finite_marker(self.to_f64())
    }
}

impl JsonElement for bf16 {
    type Json = f64;

    fn from_json(value: f64) -> bf16 {
        bf16::from_f64(value)
    }

    fn to_json(self) -> f64 {
        self.to_f64()
    }

    fn non_finite(self) -> Option<u128> {
        non_finite_marker(self.to_f64())
    }
}

pub(crate) fn app(state: AppState, max_request_bytes: usize) -> axum::Router {
    use axum::routing::{get, post};
    axum::Router::new()
        .route("/v2/models/{name}/infer", post(model_infer))
        .route(
            "/v2/models/{name}/versions/{version}/infer",
            post(model_infer),
        )
        .layer(axum::middleware::from_fn(crate::metrics::count_requests))
        .route("/metrics", get(crate::metrics::metrics))
        .route("/v2", get(server_metadata))
        .route("/v2/health/live", get(live))
        .route("/v2/health/ready", get(ready))
        .route("/v2/models/{name}", get(model_metadata))
        .route("/v2/models/{name}/config", get(model_config))
        .route(
            "/v2/models/{name}/versions/{version}/config",
            get(model_config),
        )
        .route("/v2/models/{name}/versions/{version}", get(model_metadata))
        .route("/v2/models/{name}/ready", get(model_ready))
        .route(
            "/v2/models/{name}/versions/{version}/ready",
            get(model_ready),
        )
        .route("/v2/repository/index", post(repository_index))
        .route("/v2/repository/models/{name}/load", post(repository_load))
        .route(
            "/v2/repository/models/{name}/unload",
            post(repository_unload),
        )
        .layer(axum::extract::DefaultBodyLimit::max(max_request_bytes))
        .with_state(state)
}

#[derive(serde::Deserialize)]
pub(crate) struct ModelPath {
    name: String,
    #[serde(default)]
    version: String,
}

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
    axum::extract::Path(path): axum::extract::Path<ModelPath>,
) -> Result<axum::Json<ModelMetadata>, InferError> {
    let model = state.models.find(&path.name, &path.version)?;
    let info = model.ready_info()?;
    Ok(axum::Json(ModelMetadata {
        name: model.name.clone(),
        versions: vec![model.version.to_string()],
        platform: model.platform.to_string(),
        inputs: info
            .inputs
            .iter()
            .map(|spec| (spec, info.batched).into())
            .collect(),
        outputs: info
            .outputs
            .iter()
            .map(|spec| (spec, info.batched).into())
            .collect(),
    }))
}

pub(crate) async fn model_ready(
    state: axum::extract::State<AppState>,
    axum::extract::Path(path): axum::extract::Path<ModelPath>,
) -> Result<StatusCode, InferError> {
    let model = state.models.find(&path.name, &path.version)?;
    if model.ready_info().is_ok() {
        Ok(StatusCode::OK)
    } else {
        Ok(StatusCode::SERVICE_UNAVAILABLE)
    }
}

pub(crate) async fn model_config(
    axum::extract::State(state): axum::extract::State<AppState>,
    axum::extract::Path(path): axum::extract::Path<ModelPath>,
) -> Result<axum::Json<serde_json::Value>, InferError> {
    let model = state.models.find(&path.name, &path.version)?;
    let info = model.ready_info()?;
    let config = crate::repository::effective_config(&model.config, info);
    Ok(axum::Json(crate::repository::to_json(&config)))
}

struct InferRequest {
    id: Option<String>,
    inputs: Vec<Tensor>,
    batch_size: usize,
    selected: Vec<usize>,
    encodings: Vec<Encoding>,
}

impl axum::response::IntoResponse for InferError {
    fn into_response(self) -> axum::response::Response {
        let error = self.to_string();
        let status = match self {
            InferError::BadRequest(_) => StatusCode::BAD_REQUEST,
            InferError::UnknownModel(_) | InferError::UnknownModelVersion { .. } => {
                StatusCode::NOT_FOUND
            }
            InferError::QueueFull => StatusCode::SERVICE_UNAVAILABLE,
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
    axum::extract::Path(path): axum::extract::Path<ModelPath>,
    headers: axum::http::HeaderMap,
    body: axum::body::Bytes,
) -> Result<response::InferResponse, InferError> {
    use tracing::Instrument as _;
    let span = tracing::info_span!("infer", model = %path.name);
    infer(app_state, &path, headers, body)
        .instrument(span.clone())
        .await
        .inspect_err(|error| span.in_scope(|| error.log(&path.name)))
}

async fn infer(
    app_state: AppState,
    path: &ModelPath,
    headers: axum::http::HeaderMap,
    body: axum::body::Bytes,
) -> Result<response::InferResponse, InferError> {
    let model = app_state.models.find(&path.name, &path.version)?;
    let info = model.ready_info()?;
    let request = InferRequest::from_wire(WireRequest::parse(&headers, body)?, &model)?;
    let batch_size = request.batch_size;
    let result = submit(&model.queue, request.inputs, batch_size, model.timeout).await?;
    response::InferResponse::from_inference(
        &model,
        request.id,
        result,
        &info.outputs,
        &request.selected,
        &request.encodings,
    )
}

pub(crate) async fn repository_index(
    axum::extract::State(state): axum::extract::State<AppState>,
) -> Result<axum::Json<Vec<crate::registry::IndexEntry>>, InferError> {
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

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::Request;
    use axum::response::Response;
    use tower::ServiceExt;

    async fn send(state: crate::AppState, request: Request<Body>) -> Response {
        super::app(state, 16 * 1024 * 1024)
            .oneshot(request)
            .await
            .unwrap()
    }

    async fn get(state: crate::AppState, path: &str) -> Response {
        send(state, Request::get(path).body(Body::empty()).unwrap()).await
    }

    async fn post(state: crate::AppState, path: &str, body: impl Into<Body>) -> Response {
        send(state, Request::post(path).body(body.into()).unwrap()).await
    }

    async fn bytes(response: Response) -> Vec<u8> {
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec()
    }

    async fn json(response: Response) -> serde_json::Value {
        serde_json::from_slice(&bytes(response).await).unwrap()
    }

    fn le_bytes(floats: &[f32]) -> Vec<u8> {
        floats.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    fn from_le_bytes(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    /// Binary tensor framing: the JSON head, then the raw bytes; the header says where the JSON ends.
    fn binary_request(path: &str, head: &serde_json::Value, raw: &[u8]) -> Request<Body> {
        let head = head.to_string();
        Request::post(path)
            .header("Inference-Header-Content-Length", head.len())
            .body(Body::from([head.as_bytes(), raw].concat()))
            .unwrap()
    }

    mod model_ready {
        use super::{get, json};
        use crate::AppState;
        use crate::model::{Load, Model, ModelInfo};
        use axum::http::StatusCode;
        use rstest::rstest;

        #[rstest]
        #[case::loaded(Load::Loaded(ModelInfo::resnet()), StatusCode::OK)]
        #[case::loading(Load::Loading, StatusCode::SERVICE_UNAVAILABLE)]
        #[case::failed(Load::Failed("bad onnx"), StatusCode::SERVICE_UNAVAILABLE)]
        #[tokio::test]
        async fn status_follows_the_model_load(#[case] load: Load, #[case] expected: StatusCode) {
            let (model, _jobs) = Model::stub("resnet", load);
            let state = AppState::with(vec![model]);

            let response = get(state, "/v2/models/resnet/ready").await;

            assert_eq!(response.status(), expected);
        }

        #[tokio::test]
        async fn unknown_model_is_404_with_an_error_body() {
            let (model, _jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);

            let response = get(state, "/v2/models/mobilenet/ready").await;

            assert_eq!(response.status(), StatusCode::NOT_FOUND);
            assert_eq!(
                json(response).await["error"],
                "Request for unknown model: 'mobilenet' is not found"
            );
        }
    }

    mod model_config {
        use super::{get, json};
        use crate::AppState;
        use crate::model::{Load, Model, ModelInfo};
        use axum::http::StatusCode;
        use rstest::rstest;

        #[rstest]
        #[case::latest("/v2/models/resnet/config")]
        #[case::versioned("/v2/models/resnet/versions/1/config")]
        #[tokio::test]
        async fn reports_what_the_model_runs_with(#[case] path: &str) {
            let (model, _jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);

            let response = get(state, path).await;

            assert_eq!(response.status(), StatusCode::OK);
            let config = json(response).await;
            assert_eq!(config["name"], "resnet");
            assert_eq!(config["max_batch_size"], 8);
            assert_eq!(config["input"][0]["name"], "image");
            assert_eq!(config["input"][0]["data_type"], "TYPE_FP32");
            assert_eq!(config["input"][0]["dims"], serde_json::json!([3, 224, 224]));
            // The stub's config lists no inputs or outputs: ONNX batches dynamically.
            assert_eq!(
                config["dynamic_batching"]["max_queue_delay_microseconds"],
                0
            );
        }

        #[rstest]
        #[case::loading(
            Load::Loading,
            "/v2/models/resnet/config",
            StatusCode::SERVICE_UNAVAILABLE
        )]
        #[case::unknown_model(
            Load::Loaded(ModelInfo::resnet()),
            "/v2/models/mobilenet/config",
            StatusCode::NOT_FOUND
        )]
        #[case::unknown_version(
            Load::Loaded(ModelInfo::resnet()),
            "/v2/models/resnet/versions/7/config",
            StatusCode::NOT_FOUND
        )]
        #[tokio::test]
        async fn errors_match_the_metadata_endpoint(
            #[case] load: Load,
            #[case] path: &str,
            #[case] expected_status: StatusCode,
        ) {
            let (model, _jobs) = Model::stub("resnet", load);
            let state = AppState::with(vec![model]);

            let response = get(state, path).await;

            assert_eq!(response.status(), expected_status);
            assert!(json(response).await["error"].is_string());
        }
    }

    mod model_metadata {
        use super::{get, json};
        use crate::AppState;
        use crate::model::{Load, Model, ModelInfo};
        use axum::http::StatusCode;
        use rstest::rstest;

        #[tokio::test]
        async fn describes_the_signature_the_model_loaded_with() {
            let mut info = ModelInfo::resnet();
            info.inputs[0].name = "pixels".to_string();
            info.outputs[0].item = vec![crate::tensor::Dim::Fixed(10)];
            let (model, _jobs) = Model::stub("resnet", Load::Loaded(info));
            let state = AppState::with(vec![model]);

            let response = get(state, "/v2/models/resnet").await;

            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                json(response).await,
                serde_json::json!({
                    "name": "resnet",
                    "versions": ["1"],
                    "platform": "onnxruntime_onnx",
                    "inputs": [{"name": "pixels", "datatype": "FP32", "shape": [-1, 3, 224, 224]}],
                    "outputs": [{"name": "logits", "datatype": "FP32", "shape": [-1, 10]}],
                })
            );
        }

        #[rstest]
        #[case::loading(
            Load::Loading,
            "/v2/models/resnet",
            StatusCode::SERVICE_UNAVAILABLE,
            "model resnet is not ready"
        )]
        #[case::failed(
            Load::Failed("bad onnx"),
            "/v2/models/resnet",
            StatusCode::SERVICE_UNAVAILABLE,
            "model resnet failed to load: bad onnx"
        )]
        #[case::unknown(
            Load::Loaded(ModelInfo::resnet()),
            "/v2/models/mobilenet",
            StatusCode::NOT_FOUND,
            "Request for unknown model: 'mobilenet' is not found"
        )]
        #[tokio::test]
        async fn errors_carry_a_status_and_a_reason(
            #[case] load: Load,
            #[case] path: &str,
            #[case] expected_status: StatusCode,
            #[case] expected_error: &str,
        ) {
            let (model, _jobs) = Model::stub("resnet", load);
            let state = AppState::with(vec![model]);

            let response = get(state, path).await;

            assert_eq!(response.status(), expected_status);
            assert_eq!(json(response).await["error"], expected_error);
        }
    }

    mod model_infer {
        use super::{get, json, post};
        use crate::AppState;
        use crate::model::{Load, Model, ModelInfo, Worker};
        use crate::tensor::{DataType, Shape, Tensor};
        use axum::http::StatusCode;
        use rstest::rstest;
        use serde_json::json;

        const IMAGE: usize = 3 * 224 * 224;

        #[rstest]
        // Garbage at the limit reaches the handler, which rejects it as invalid JSON.
        #[case::at_the_limit(1024, StatusCode::BAD_REQUEST)]
        #[case::over_the_limit(1025, StatusCode::PAYLOAD_TOO_LARGE)]
        #[tokio::test]
        async fn the_body_limit_is_the_configured_one(
            #[case] body_len: usize,
            #[case] expected: StatusCode,
        ) {
            use axum::{body::Body, http::Request};
            use tower::ServiceExt;
            let (model, _jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let request = Request::post("/v2/models/resnet/infer")
                .body(Body::from(vec![b'x'; body_len]))
                .unwrap();

            // 1 KiB is far below axum's own 2 MiB default, so a 413 here comes from the argument.
            let response = crate::http::app(AppState::with(vec![model]), 1024)
                .oneshot(request)
                .await
                .unwrap();

            assert_eq!(response.status(), expected);
        }

        fn valid_request() -> String {
            json!({
                "inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]}],
            })
            .to_string()
        }

        #[tokio::test]
        async fn answers_with_the_logits_and_echoes_the_id() {
            let logits: Vec<f32> = (0..1000).map(|i| i as f32).collect();
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);
            let reply = logits.clone();
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                assert_eq!(job.tensors[0].f32s().collect::<Vec<_>>(), vec![0.0; IMAGE]);
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![reply])))
                    .unwrap();
            });
            let request = json!({
                "id": "req-42",
                "inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]}],
            });

            let response = post(state, "/v2/models/resnet/infer", request.to_string()).await;

            worker.await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                json(response).await,
                json!({
                    "model_name": "resnet",
                    "model_version": "1",
                    "id": "req-42",
                    "outputs": [{"name": "logits", "shape": [1, 1000], "datatype": "FP32", "data": logits}],
                })
            );
        }

        #[tokio::test]
        async fn a_request_of_two_rows_gets_both_rows_back_in_order() {
            let pixels: Vec<f32> = (0..2 * 784).map(|i| i as f32).collect();
            let probs: Vec<f32> = (0..2 * 10).map(|i| i as f32).collect();
            let (model, mut jobs) = Model::stub("mnist", Load::Loaded(ModelInfo::mnist()));
            let state = AppState::with(vec![model]);
            let (expected, reply) = (pixels.clone(), probs.clone());
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                assert_eq!(job.tensors[0].shape().dims()[0], 2);
                assert_eq!(job.tensors[0].f32s().collect::<Vec<_>>(), expected);
                job.reply
                    .send(Ok(crate::engine::InferenceOutput {
                        tensors: vec![crate::tensor::Tensor::from_f32(&reply, vec![2, 10])],
                    }))
                    .unwrap();
            });
            let request = json!({
                "inputs": [{"name": "pixels", "shape": [2, 784], "datatype": "FP32", "data": pixels}],
            });

            let response = post(state, "/v2/models/mnist/infer", request.to_string()).await;

            worker.await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                json(response).await["outputs"],
                json!([{"name": "probs", "shape": [2, 10], "datatype": "FP32", "data": probs}])
            );
        }

        #[tokio::test]
        async fn omits_the_id_when_the_request_has_none() {
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);
            tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![
                        vec![0.0; 1000],
                    ])))
                    .unwrap();
            });

            let response = post(state, "/v2/models/resnet/infer", valid_request()).await;

            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(json(response).await.get("id"), None);
        }

        #[tokio::test]
        async fn concurrent_requests_each_get_their_own_reply() {
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);
            let worker = tokio::spawn(async move {
                let first = jobs.recv().await.unwrap();
                let second = jobs.recv().await.unwrap();
                // Answer in reverse order: routing must follow the job, not arrival.
                for job in [second, first] {
                    let tag = job.tensors[0].f32s().next().unwrap();
                    job.reply
                        .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![
                            vec![tag; 1000],
                        ])))
                        .unwrap();
                }
            });
            let tagged = |tag: f32| {
                let mut data = vec![0.0; IMAGE];
                data[0] = tag;
                json!({"inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": data}]})
                    .to_string()
            };

            let (one, two) = tokio::join!(
                post(state.clone(), "/v2/models/resnet/infer", tagged(1.0)),
                post(state, "/v2/models/resnet/infer", tagged(2.0)),
            );

            worker.await.unwrap();
            assert_eq!(json(one).await["outputs"][0]["data"][0], 1.0);
            assert_eq!(json(two).await["outputs"][0]["data"][0], 2.0);
        }

        #[rstest]
        #[case::unknown_model(
            Load::Loaded(ModelInfo::resnet()),
            "/v2/models/mobilenet/infer",
            StatusCode::NOT_FOUND,
            "Request for unknown model: 'mobilenet' is not found"
        )]
        #[case::model_loading(
            Load::Loading,
            "/v2/models/resnet/infer",
            StatusCode::SERVICE_UNAVAILABLE,
            "model resnet is not ready"
        )]
        #[case::model_failed(
            Load::Failed("bad onnx"),
            "/v2/models/resnet/infer",
            StatusCode::SERVICE_UNAVAILABLE,
            "model resnet failed to load: bad onnx"
        )]
        #[tokio::test]
        async fn a_model_that_cannot_serve_is_refused_before_queueing(
            #[case] load: Load,
            #[case] path: &str,
            #[case] expected_status: StatusCode,
            #[case] expected_error: &str,
        ) {
            let (model, mut jobs) = Model::stub("resnet", load);
            let state = AppState::with(vec![model]);

            let response = post(state, path, valid_request()).await;

            assert_eq!(response.status(), expected_status);
            assert_eq!(json(response).await["error"], expected_error);
            assert!(jobs.try_recv().is_err(), "the request was queued");
        }

        #[tokio::test]
        async fn each_input_is_decoded_with_its_own_datatype() {
            let (model, mut jobs) = Model::stub("pair", Load::Loaded(ModelInfo::two_inputs()));
            let state = AppState::with(vec![model]);
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                let ids: Vec<u8> = [i64::MAX, -1, 0, 7]
                    .iter()
                    .flat_map(|id| id.to_le_bytes())
                    .collect();
                assert_eq!(
                    job.tensors,
                    vec![
                        Tensor::from_bytes(ids.into(), Shape::new(vec![1, 4]), DataType::Int64),
                        Tensor::from_f32(&[0.5], vec![1, 1]),
                    ]
                );
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![vec![
                        0.0;
                        4
                    ]])))
                    .unwrap();
            });
            let request = json!({"inputs": [
                {"name": "scale", "shape": [1, 1], "datatype": "FP32", "data": [0.5]},
                {"name": "ids", "shape": [1, 4], "datatype": "INT64", "data": [i64::MAX, -1, 0, 7]},
            ]});

            let response = post(state, "/v2/models/pair/infer", request.to_string()).await;

            assert_eq!(response.status(), StatusCode::OK);
            worker.await.unwrap();
        }

        #[tokio::test]
        async fn inputs_with_different_batches_are_refused_before_the_batch_limit() {
            let (model, mut jobs) = Model::stub("pair", Load::Loaded(ModelInfo::two_inputs()));
            let state = AppState::with(vec![model]);
            let request = json!({"inputs": [
                {"name": "ids", "shape": [2, 4], "datatype": "INT64", "data": vec![1; 8]},
                {"name": "scale", "shape": [9, 1], "datatype": "FP32", "data": vec![1; 9]},
            ]});

            let response = post(state, "/v2/models/pair/infer", request.to_string()).await;

            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                json(response).await["error"],
                "input 'scale' batch size does not match other inputs for 'pair'"
            );
            assert!(jobs.try_recv().is_err(), "the request was queued");
        }

        #[rstest]
        #[case::wrong_input_name(
            json!({"inputs": [{"name": "picture", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]}]}).to_string(),
            "unexpected inference input"
        )]
        #[case::wrong_datatype(
            json!({"inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP16", "data": vec![0.0; IMAGE]}]}).to_string(),
            "inference input 'image' data-type is 'FP16', but model 'resnet' expects 'FP32'"
        )]
        #[case::wrong_shape(
            json!({"inputs": [{"name": "image", "shape": [1, 224, 224, 3], "datatype": "FP32", "data": vec![0.0; IMAGE]}]}).to_string(),
            "unexpected shape for input 'image'"
        )]
        #[case::batch_over_max(
            json!({"inputs": [{"name": "image", "shape": [9, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; 9 * IMAGE]}]}).to_string(),
            "inference request batch-size must be <= 8 for 'resnet'"
        )]
        #[case::negative_batch(
            json!({"inputs": [{"name": "image", "shape": [-1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]}]}).to_string(),
            "inference request batch-size must be >= 1 for 'resnet'"
        )]
        #[case::data_shorter_than_shape(
            json!({"inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE - 1]}]}).to_string(),
            "Unable to parse 'data': Shape does not match true shape of 'data' field"
        )]
        #[case::two_inputs(
            json!({"inputs": [
                {"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]},
                {"name": "extra", "shape": [1], "datatype": "FP32", "data": [0.0]},
            ]}).to_string(),
            "expected 1 inputs but got 2 inputs"
        )]
        #[case::duplicate_input(
            json!({"inputs": [
                {"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]},
                {"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]},
            ]}).to_string(),
            "input 'image' already exists in request"
        )]
        #[case::no_inputs(json!({"inputs": []}).to_string(), "expected 1 inputs but got 0 inputs")]
        #[case::truncated_json("{".to_string(), "invalid JSON")]
        #[case::inputs_not_a_list(json!({"inputs": "wrong type"}).to_string(), "invalid JSON")]
        #[tokio::test]
        async fn a_malformed_request_is_400_and_never_queued(
            #[case] request: String,
            #[case] error_contains: &str,
        ) {
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);

            let response = post(state, "/v2/models/resnet/infer", request).await;

            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let error = json(response).await["error"].to_string();
            assert!(error.contains(error_contains), "{error}");
            assert!(jobs.try_recv().is_err(), "the request was queued");
        }

        #[rstest]
        #[case::worker_is_gone(
            Worker::IsGone,
            StatusCode::SERVICE_UNAVAILABLE,
            "worker unavailable"
        )]
        #[case::queue_is_full(Worker::IsBusy, StatusCode::SERVICE_UNAVAILABLE, "queue is full")]
        #[case::inference_fails(
            Worker::Fails("inference failed"),
            StatusCode::INTERNAL_SERVER_ERROR,
            "inference failed"
        )]
        #[case::reply_dropped(
            Worker::DropsTheReply,
            StatusCode::SERVICE_UNAVAILABLE,
            "worker unavailable"
        )]
        #[case::worker_stalls(Worker::Stalls, StatusCode::GATEWAY_TIMEOUT, "request timed out")]
        // Paused: the stalled case would otherwise wait out the real 500 ms deadline.
        #[tokio::test(start_paused = true)]
        async fn a_worker_failure_maps_to_a_status(
            #[case] worker: Worker,
            #[case] expected_status: StatusCode,
            #[case] expected_error: &str,
        ) {
            let (model, jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let _worker = worker.start(&model, jobs);
            let state = AppState::with(vec![model]);

            let response = post(state, "/v2/models/resnet/infer", valid_request()).await;

            assert_eq!(response.status(), expected_status);
            assert_eq!(json(response).await["error"], expected_error);
        }

        #[tokio::test]
        async fn get_is_405() {
            let (model, _jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);

            let response = get(state, "/v2/models/resnet/infer").await;

            assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
        }
    }

    mod binary_input {
        use super::{binary_request, json, le_bytes, send};
        use crate::AppState;
        use crate::model::{Load, Model, ModelInfo};
        use crate::tensor::{DataType, Shape, Tensor};
        use axum::body::Body;
        use axum::http::{Request, StatusCode};
        use rstest::rstest;
        use serde_json::{Value, json};

        const IMAGE: usize = 3 * 224 * 224;

        fn head(binary_data_size: usize) -> Value {
            json!({
                "id": "bin-1",
                "inputs": [{
                    "name": "image",
                    "shape": [1, 3, 224, 224],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": binary_data_size},
                }],
            })
        }

        #[tokio::test]
        async fn is_decoded_little_endian_in_order() {
            // Distinct first and last values catch offset and byte-order mistakes.
            let mut image = vec![0.0f32; IMAGE];
            image[0] = 1.5;
            image[IMAGE - 1] = -7.25;
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);
            let expected = image.clone();
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                assert_eq!(job.tensors[0].f32s().collect::<Vec<_>>(), expected);
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![
                        vec![0.0; 1000],
                    ])))
                    .unwrap();
            });
            let request = binary_request(
                "/v2/models/resnet/infer",
                &head(4 * IMAGE),
                &le_bytes(&image),
            );

            let response = send(state, request).await;

            worker.await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(json(response).await["id"], "bin-1");
        }

        #[tokio::test]
        async fn a_request_of_two_rows_gets_both_rows_back_in_order() {
            let pixels: Vec<f32> = (0..2 * 784).map(|i| i as f32).collect();
            let probs: Vec<f32> = (0..2 * 10).map(|i| i as f32).collect();
            let (model, mut jobs) = Model::stub("mnist", Load::Loaded(ModelInfo::mnist()));
            let state = AppState::with(vec![model]);
            let (expected, reply) = (pixels.clone(), probs.clone());
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                assert_eq!(job.tensors[0].shape().dims()[0], 2);
                assert_eq!(job.tensors[0].f32s().collect::<Vec<_>>(), expected);
                job.reply
                    .send(Ok(crate::engine::InferenceOutput {
                        tensors: vec![crate::tensor::Tensor::from_f32(&reply, vec![2, 10])],
                    }))
                    .unwrap();
            });
            let head = json!({
                "inputs": [{
                    "name": "pixels",
                    "shape": [2, 784],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": 4 * 2 * 784},
                }],
            });
            let request = binary_request("/v2/models/mnist/infer", &head, &le_bytes(&pixels));

            let response = send(state, request).await;

            worker.await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                json(response).await["outputs"],
                json!([{"name": "probs", "shape": [2, 10], "datatype": "FP32", "data": probs}])
            );
        }

        #[tokio::test]
        async fn several_inputs_are_cut_in_request_order_then_reordered() {
            let ids: Vec<u8> = (1i64..=8).flat_map(i64::to_le_bytes).collect();
            let scale = le_bytes(&[0.5, -2.0]);
            let (model, mut jobs) = Model::stub("pair", Load::Loaded(ModelInfo::two_inputs()));
            let state = AppState::with(vec![model]);
            let head = json!({"inputs": [
                {"name": "scale", "shape": [2, 1], "datatype": "FP32",
                 "parameters": {"binary_data_size": scale.len()}},
                {"name": "ids", "shape": [2, 4], "datatype": "INT64",
                 "parameters": {"binary_data_size": ids.len()}},
            ]});
            let (expected_ids, expected_scale) = (ids.clone(), scale.clone());
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                assert_eq!(job.batch_size, 2);
                assert_eq!(
                    job.tensors,
                    vec![
                        Tensor::from_bytes(
                            expected_ids.into(),
                            Shape::new(vec![2, 4]),
                            DataType::Int64
                        ),
                        Tensor::from_bytes(
                            expected_scale.into(),
                            Shape::new(vec![2, 1]),
                            DataType::Fp32
                        ),
                    ]
                );
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![vec![
                        0.0;
                        8
                    ]])))
                    .unwrap();
            });

            let response = send(
                state,
                binary_request("/v2/models/pair/infer", &head, &[scale, ids].concat()),
            )
            .await;

            assert_eq!(response.status(), StatusCode::OK);
            worker.await.unwrap();
        }

        #[rstest]
        #[case::header_past_the_body(
            head(4 * IMAGE),
            vec![0; 4 * IMAGE],
            Some("100000000"),
            "inference header size should be in range (0, "
        )]
        #[case::header_not_a_number(
            head(4 * IMAGE),
            vec![0; 4 * IMAGE],
            Some("abc"),
            "invalid Inference-Header-Content-Length"
        )]
        #[case::fewer_bytes_than_announced(
            head(4 * IMAGE),
            vec![0; 4 * IMAGE - 4],
            None,
            "unexpected size for input 'image', expecting 4 additional bytes for model 'resnet'"
        )]
        #[case::more_bytes_than_announced(
            head(4 * IMAGE),
            vec![0; 4 * IMAGE + 4],
            None,
            "unexpected additional input data for model 'resnet'"
        )]
        #[case::announced_size_is_not_one_image(
            head(4 * IMAGE - 4),
            vec![0; 4 * IMAGE - 4],
            None,
            "input byte size mismatch for input 'image' for model 'resnet'. Expected 602112, got 602108"
        )]
        #[case::data_and_binary_together(
            json!({"inputs": [{
                "name": "image",
                "shape": [1, 3, 224, 224],
                "datatype": "FP32",
                "parameters": {"binary_data_size": 4 * IMAGE},
                "data": vec![0.0; IMAGE],
            }]}),
            vec![0; 4 * IMAGE],
            None,
            "unknown field `data`"
        )]
        #[case::json_data_plus_unannounced_bytes(
            json!({"inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]}]}),
            vec![0; 4],
            None,
            "invalid JSON"
        )]
        #[tokio::test]
        async fn an_inconsistent_request_is_400_and_never_queued(
            #[case] head: Value,
            #[case] raw: Vec<u8>,
            #[case] header: Option<&str>,
            #[case] error_contains: &str,
        ) {
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);
            let head = head.to_string();
            let request = Request::post("/v2/models/resnet/infer")
                .header(
                    "Inference-Header-Content-Length",
                    header.map_or(head.len().to_string(), str::to_string),
                )
                .body(Body::from([head.as_bytes(), &raw].concat()))
                .unwrap();

            let response = send(state, request).await;

            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let error = json(response).await["error"].to_string();
            assert!(error.contains(error_contains), "{error}");
            assert!(jobs.try_recv().is_err(), "the request was queued");
        }
    }

    mod binary_output {
        use super::{bytes, from_le_bytes, json, post};
        use crate::AppState;
        use crate::model::{Load, Model, ModelInfo};
        use axum::http::StatusCode;
        use rstest::rstest;
        use serde_json::{Value, json};

        const IMAGE: usize = 3 * 224 * 224;

        fn valid_request_with(fields: Value) -> String {
            let mut request = json!({
                "inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]}],
            });
            for (field, value) in fields.as_object().unwrap() {
                request[field] = value.clone();
            }
            request.to_string()
        }

        #[rstest]
        #[case::every_output_binary(json!({"parameters": {"binary_data_output": true}}))]
        #[case::our_output_binary(
            json!({"outputs": [{"name": "logits", "parameters": {"binary_data": true}}]})
        )]
        #[case::our_output_binary_overrides_every_output_not_binary(json!({
            "parameters": {"binary_data_output": false},
            "outputs": [{"name": "logits", "parameters": {"binary_data": true}}],
        }))]
        #[tokio::test]
        async fn is_the_raw_logits_after_the_json_head(#[case] fields: Value) {
            let logits: Vec<f32> = (0..1000).map(|i| i as f32).collect();
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);
            let reply = logits.clone();
            tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![reply])))
                    .unwrap();
            });

            let response = post(state, "/v2/models/resnet/infer", valid_request_with(fields)).await;

            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                response.headers()["content-type"],
                "application/octet-stream"
            );
            let head_len: usize = response.headers()["inference-header-content-length"]
                .to_str()
                .unwrap()
                .parse()
                .unwrap();
            let body = bytes(response).await;
            let (head, raw) = body.split_at(head_len);
            assert_eq!(
                serde_json::from_slice::<Value>(head).unwrap(),
                json!({
                    "model_name": "resnet",
                    "model_version": "1",
                    "outputs": [{
                        "name": "logits",
                        "shape": [1, 1000],
                        "datatype": "FP32",
                        "parameters": {"binary_data_size": 4000},
                    }],
                })
            );
            assert_eq!(from_le_bytes(raw), logits);
        }

        #[rstest]
        #[case::every_output_not_binary(json!({"parameters": {"binary_data_output": false}}))]
        #[case::our_output_not_binary(
            json!({"outputs": [{"name": "logits", "parameters": {"binary_data": false}}]})
        )]
        #[case::our_output_without_parameters(json!({"outputs": [{"name": "logits"}]}))]
        #[case::our_output_not_binary_overrides_every_output_binary(json!({
            "parameters": {"binary_data_output": true},
            "outputs": [{"name": "logits", "parameters": {"binary_data": false}}],
        }))]
        #[tokio::test]
        async fn stays_json_unless_our_output_is_asked_as_binary(#[case] fields: Value) {
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);
            tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![
                        vec![0.0; 1000],
                    ])))
                    .unwrap();
            });

            let response = post(state, "/v2/models/resnet/infer", valid_request_with(fields)).await;

            assert_eq!(response.status(), StatusCode::OK);
            assert!(
                !response
                    .headers()
                    .contains_key("inference-header-content-length")
            );
            assert_eq!(
                json(response).await["outputs"][0]["data"],
                json!(vec![0.0; 1000])
            );
        }
    }

    mod multi_model {
        use super::{get, json, post};
        use crate::AppState;
        use crate::model::{Load, Model, ModelInfo};
        use axum::http::StatusCode;
        use rstest::rstest;
        use serde_json::json;

        const IMAGE: usize = 3 * 224 * 224;

        fn mobilenet_info() -> ModelInfo {
            let mut info = ModelInfo::resnet();
            info.inputs[0].name = "input".to_string();
            info
        }

        #[tokio::test]
        async fn each_model_gets_its_own_requests_and_answers_as_itself() {
            let (resnet, mut resnet_jobs) =
                Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let (mut mobilenet, mut mobilenet_jobs) =
                Model::stub("mobilenet", Load::Loaded(mobilenet_info()));
            mobilenet.version = 3;
            let state = AppState::with(vec![resnet, mobilenet]);
            let worker = tokio::spawn(async move {
                let job = mobilenet_jobs.recv().await.unwrap();
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![
                        vec![0.0; 1000],
                    ])))
                    .unwrap();
            });
            let request = json!({
                "inputs": [{"name": "input", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]}],
            });

            let response = post(state, "/v2/models/mobilenet/infer", request.to_string()).await;

            worker.await.unwrap();
            assert!(
                resnet_jobs.try_recv().is_err(),
                "resnet's queue got mobilenet's request"
            );
            let body = json(response).await;
            assert_eq!(body["model_name"], "mobilenet");
            assert_eq!(body["model_version"], "3");
        }

        #[tokio::test]
        async fn metadata_is_per_model() {
            let (resnet, _resnet_jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let (mut mobilenet, _mobilenet_jobs) =
                Model::stub("mobilenet", Load::Loaded(mobilenet_info()));
            mobilenet.version = 3;
            let state = AppState::with(vec![resnet, mobilenet]);

            let (resnet, mobilenet) = tokio::join!(
                get(state.clone(), "/v2/models/resnet"),
                get(state, "/v2/models/mobilenet"),
            );

            let (resnet, mobilenet) = (json(resnet).await, json(mobilenet).await);
            assert_eq!(resnet["versions"], json!(["1"]));
            assert_eq!(resnet["inputs"][0]["name"], "image");
            assert_eq!(mobilenet["versions"], json!(["3"]));
            assert_eq!(mobilenet["inputs"][0]["name"], "input");
        }

        #[rstest]
        #[case::other_still_loading(Load::Loading)]
        #[case::other_failed(Load::Failed("no engine for compute capability 8.9"))]
        #[tokio::test]
        async fn readiness_is_per_model(#[case] other: Load) {
            let (resnet, _resnet_jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let (mobilenet, _mobilenet_jobs) = Model::stub("mobilenet", other);
            let state = AppState::with(vec![resnet, mobilenet]);

            let (resnet, mobilenet) = tokio::join!(
                get(state.clone(), "/v2/models/resnet/ready"),
                get(state, "/v2/models/mobilenet/ready"),
            );

            assert_eq!(resnet.status(), StatusCode::OK);
            assert_eq!(mobilenet.status(), StatusCode::SERVICE_UNAVAILABLE);
        }
    }

    /// The handler must follow the loaded signature, not ResNet's constants.
    mod another_signature {
        use super::{binary_request, bytes, from_le_bytes, json, le_bytes, post, send};
        use crate::AppState;
        use crate::model::{Load, Model, ModelInfo};
        use axum::http::StatusCode;
        use rstest::rstest;
        use serde_json::json;

        #[tokio::test]
        async fn json_infer_uses_the_model_tensors() {
            let probs: Vec<f32> = (0..10).map(|i| i as f32).collect();
            let (model, mut jobs) = Model::stub("mnist", Load::Loaded(ModelInfo::mnist()));
            let state = AppState::with(vec![model]);
            let reply = probs.clone();
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                assert_eq!(job.tensors[0].f32s().count(), 784);
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![reply])))
                    .unwrap();
            });
            let request = json!({
                "inputs": [{"name": "pixels", "shape": [1, 784], "datatype": "FP32", "data": vec![0.0; 784]}],
            });

            let response = post(state, "/v2/models/mnist/infer", request.to_string()).await;

            worker.await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                json(response).await["outputs"],
                json!([{"name": "probs", "shape": [1, 10], "datatype": "FP32", "data": probs}])
            );
        }

        #[rstest]
        #[case::resnet_request(json!({
            "inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; 3 * 224 * 224]}],
        }))]
        #[case::resnet_shape(json!({
            "inputs": [{"name": "pixels", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; 3 * 224 * 224]}],
        }))]
        #[case::short_data(json!({
            "inputs": [{"name": "pixels", "shape": [1, 784], "datatype": "FP32", "data": vec![0.0; 783]}],
        }))]
        #[tokio::test]
        async fn a_request_shaped_for_another_model_is_400_and_never_queued(
            #[case] request: serde_json::Value,
        ) {
            let (model, mut jobs) = Model::stub("mnist", Load::Loaded(ModelInfo::mnist()));
            let state = AppState::with(vec![model]);

            let response = post(state, "/v2/models/mnist/infer", request.to_string()).await;

            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(jobs.try_recv().is_err(), "the request was queued");
        }

        #[tokio::test]
        async fn binary_in_and_out_use_the_model_tensor_names() {
            let probs: Vec<f32> = (0..10).map(|i| i as f32).collect();
            let (model, mut jobs) = Model::stub("mnist", Load::Loaded(ModelInfo::mnist()));
            let state = AppState::with(vec![model]);
            let reply = probs.clone();
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![reply])))
                    .unwrap();
            });
            let head = json!({
                "outputs": [{"name": "probs", "parameters": {"binary_data": true}}],
                "inputs": [{
                    "name": "pixels",
                    "shape": [1, 784],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": 4 * 784},
                }],
            });
            let request = binary_request("/v2/models/mnist/infer", &head, &le_bytes(&[0.0; 784]));

            let response = send(state, request).await;

            worker.await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body = bytes(response).await;
            assert_eq!(from_le_bytes(&body[body.len() - 40..]), probs);
        }
    }

    mod datatypes {
        use super::{json, post};
        use crate::AppState;
        use crate::engine::InferenceOutput;
        use crate::model::{Load, Model, ModelInfo, TensorInfo};
        use crate::tensor::{DataType, Shape, Tensor};
        use axum::http::StatusCode;
        use rstest::rstest;
        use serde_json::{Value, json};

        fn model(input: DataType, output: DataType) -> ModelInfo {
            let tensor = |name: &str, datatype| {
                TensorInfo::new(name.to_string(), datatype, &[-1, 3]).unwrap()
            };
            ModelInfo::from_lists(vec![tensor("x", input)], vec![tensor("y", output)]).unwrap()
        }

        /// Sends `data` as JSON, checks the bytes the backend receives, and replies
        /// with `reply`; returns the response's output tensor.
        async fn round_trip(
            info: ModelInfo,
            data: Value,
            expected_bytes: Vec<u8>,
            reply: Tensor,
        ) -> Value {
            let datatype = info.inputs[0].datatype.as_str();
            let (model, mut jobs) = Model::stub("m", Load::Loaded(info));
            let state = AppState::with(vec![model]);
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                assert_eq!(job.tensors[0].as_bytes(), expected_bytes);
                job.reply
                    .send(Ok(InferenceOutput {
                        tensors: vec![reply],
                    }))
                    .unwrap();
            });
            let request = json!({
                "inputs": [{"name": "x", "shape": [1, 3], "datatype": datatype, "data": data}],
            });

            let response = post(state, "/v2/models/m/infer", request.to_string()).await;

            worker.await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            json(response).await["outputs"][0].clone()
        }

        fn le(values: &[i64]) -> Vec<u8> {
            values.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        #[tokio::test]
        async fn int64_stays_exact_above_two_to_the_53() {
            let values = [9_007_199_254_740_993, -1, i64::MIN];
            let bytes = le(&values);
            let reply = Tensor::from_bytes(
                bytes.clone().into(),
                Shape::new(vec![1, 3]),
                DataType::Int64,
            );

            let output = round_trip(
                model(DataType::Int64, DataType::Int64),
                json!(values),
                bytes,
                reply,
            )
            .await;

            assert_eq!(output["datatype"], "INT64");
            assert_eq!(output["data"], json!(values));
        }

        #[tokio::test]
        async fn bool_is_true_and_false_in_json_and_one_byte_per_value() {
            let reply =
                Tensor::from_bytes(vec![0, 1, 1].into(), Shape::new(vec![1, 3]), DataType::Bool);

            let output = round_trip(
                model(DataType::Bool, DataType::Bool),
                json!([true, false, true]),
                vec![1, 0, 1],
                reply,
            )
            .await;

            assert_eq!(output["datatype"], "BOOL");
            assert_eq!(output["data"], json!([false, true, true]));
        }

        #[tokio::test]
        async fn an_output_shape_comes_from_the_tensor_the_backend_returns() {
            let mut info = model(DataType::Bool, DataType::Fp32);
            info.outputs[0].item = vec![crate::tensor::Dim::Any, crate::tensor::Dim::Fixed(3)];
            let reply = Tensor::from_f32(&[0.0; 6], vec![1, 2, 3]);

            let output = round_trip(info, json!([true, false, true]), vec![1, 0, 1], reply).await;

            assert_eq!(output["shape"], json!([1, 2, 3]));
        }

        #[tokio::test]
        async fn each_output_is_written_with_its_own_datatype() {
            let reply = Tensor::from_f32(&[0.5, -1.5, 2.0], vec![1, 3]);

            let output = round_trip(
                model(DataType::Int64, DataType::Fp32),
                json!([1, 2, 3]),
                le(&[1, 2, 3]),
                reply,
            )
            .await;

            assert_eq!(output["datatype"], "FP32");
            assert_eq!(output["data"], json!([0.5, -1.5, 2.0]));
        }

        fn bits(values: &[u16]) -> Vec<u8> {
            values.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        #[tokio::test]
        async fn fp16_rounds_once_accepts_integers_and_overflows_to_inf() {
            let output = round_trip(
                model(DataType::Fp16, DataType::Fp16),
                json!([0.1, 1, 70000]),
                bits(&[0x2E66, 0x3C00, 0x7C00]),
                Tensor::from_bytes(
                    bits(&[0x2E66, 0x3C00, 0xC000]).into(),
                    Shape::new(vec![1, 3]),
                    DataType::Fp16,
                ),
            )
            .await;

            assert_eq!(output["datatype"], "FP16");
            assert_eq!(output["data"], json!([0.0999755859375, 1.0, -2.0]));
        }

        #[tokio::test]
        async fn bf16_keeps_the_fp32_range_with_less_precision() {
            let output = round_trip(
                model(DataType::Bf16, DataType::Bf16),
                json!([0.1, 70000, 1e38]),
                bits(&[0x3DCD, 0x4789, 0x7E96]),
                Tensor::from_bytes(
                    bits(&[0x3DCD, 0x4789, 0x3F80]).into(),
                    Shape::new(vec![1, 3]),
                    DataType::Bf16,
                ),
            )
            .await;

            assert_eq!(output["datatype"], "BF16");
            assert_eq!(output["data"], json!([0.10009765625, 70144.0, 1.0]));
        }

        #[tokio::test]
        async fn half_precision_keeps_the_sign_of_zero() {
            for datatype in [DataType::Fp16, DataType::Bf16] {
                let output = round_trip(
                    model(datatype, datatype),
                    json!([-0.0, 0.0, -0.0]),
                    bits(&[0x8000, 0x0000, 0x8000]),
                    Tensor::from_bytes(
                        bits(&[0x8000, 0, 0]).into(),
                        Shape::new(vec![1, 3]),
                        datatype,
                    ),
                )
                .await;

                assert_eq!(output["data"].to_string(), "[-0.0,0.0,0.0]", "{datatype:?}");
            }
        }

        #[tokio::test]
        async fn non_finite_outputs_are_written_like_triton() {
            for datatype in [
                DataType::Fp16,
                DataType::Fp32,
                DataType::Fp64,
                DataType::Bf16,
            ] {
                let (model, mut jobs) =
                    Model::stub("m", Load::Loaded(model(DataType::Fp32, datatype)));
                let state = AppState::with(vec![model]);
                let worker = tokio::spawn(async move {
                    let job = jobs.recv().await.unwrap();
                    let bytes = match datatype {
                        DataType::Fp16 => bits(&[0x7C00, 0xFC00, 0x7E00]),
                        DataType::Bf16 => bits(&[0x7F80, 0xFF80, 0x7FC0]),
                        DataType::Fp64 => [f64::INFINITY, f64::NEG_INFINITY, f64::NAN]
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect(),
                        _ => [f32::INFINITY, f32::NEG_INFINITY, f32::NAN]
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect(),
                    };
                    let reply = Tensor::from_bytes(bytes.into(), Shape::new(vec![1, 3]), datatype);
                    job.reply
                        .send(Ok(InferenceOutput {
                            tensors: vec![reply],
                        }))
                        .unwrap();
                });
                let request = json!({
                    "id": "\u{1}NaN",
                    "inputs": [{"name": "x", "shape": [1, 3], "datatype": "FP32", "data": [1, 2, 3]}],
                });

                let response = post(state, "/v2/models/m/infer", request.to_string()).await;

                worker.await.unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let text = String::from_utf8(super::bytes(response).await).unwrap();
                assert!(
                    text.contains(r#""data":[Infinity,-Infinity,NaN]"#),
                    "{datatype:?}: {text}"
                );
                assert!(text.contains(r#""id":"\u0001NaN""#), "{text}");
            }
        }

        #[tokio::test]
        async fn fp64_stays_exact() {
            let values = [0.1, 1e308, f64::MIN_POSITIVE];
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let reply =
                Tensor::from_bytes(bytes.clone().into(), Shape::new(vec![1, 3]), DataType::Fp64);

            let output = round_trip(
                model(DataType::Fp64, DataType::Fp64),
                json!(values),
                bytes,
                reply,
            )
            .await;

            assert_eq!(output["datatype"], "FP64");
            assert_eq!(output["data"], json!(values));
        }

        #[tokio::test]
        async fn fp16_input_with_an_fp32_output() {
            let output = round_trip(
                model(DataType::Fp16, DataType::Fp32),
                json!([0.5, -1.5, 2]),
                bits(&[0x3800, 0xBE00, 0x4000]),
                Tensor::from_f32(&[0.5, -1.5, 2.0], vec![1, 3]),
            )
            .await;

            assert_eq!(output["datatype"], "FP32");
            assert_eq!(output["data"], json!([0.5, -1.5, 2.0]));
        }

        #[rstest]
        #[case::above_uint8(DataType::Uint8, json!([1, 300, 2]))]
        #[case::negative_unsigned(DataType::Uint32, json!([1, -1, 2]))]
        #[case::fraction_for_an_integer(DataType::Int32, json!([1, 1.5, 2]))]
        #[case::number_for_a_bool(DataType::Bool, json!([1, 0, 1]))]
        #[case::bool_for_a_number(DataType::Int64, json!([true, false, true]))]
        #[tokio::test]
        async fn data_that_does_not_fit_the_datatype_is_400_and_never_queued(
            #[case] datatype: DataType,
            #[case] data: Value,
        ) {
            let (model, mut jobs) = Model::stub("m", Load::Loaded(model(datatype, datatype)));
            let state = AppState::with(vec![model]);
            let request = json!({
                "inputs": [{"name": "x", "shape": [1, 3], "datatype": datatype.as_str(), "data": data}],
            });

            let response = post(state, "/v2/models/m/infer", request.to_string()).await;

            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(jobs.try_recv().is_err(), "the request was queued");
        }

        #[tokio::test]
        async fn another_datatype_with_numbers_still_names_both_datatypes() {
            let (model, _jobs) =
                Model::stub("m", Load::Loaded(model(DataType::Int64, DataType::Int64)));
            let state = AppState::with(vec![model]);
            let request = json!({
                "inputs": [{"name": "x", "shape": [1, 3], "datatype": "FP32", "data": [1, 2, 3]}],
            });

            let response = post(state, "/v2/models/m/infer", request.to_string()).await;

            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                json(response).await["error"],
                "inference input 'x' data-type is 'FP32', but model 'm' expects 'INT64'"
            );
        }
    }

    mod versioned_routes {
        use super::{get, json, post};
        use crate::AppState;
        use crate::model::{Load, Model, ModelInfo};
        use axum::http::StatusCode;
        use rstest::rstest;
        use serde_json::json;

        const IMAGE: usize = 3 * 224 * 224;

        fn request() -> String {
            json!({
                "inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]}],
            })
            .to_string()
        }

        #[rstest]
        #[case::metadata_other("GET", "/v2/models/resnet/versions/2", StatusCode::NOT_FOUND)]
        #[case::ready_other("GET", "/v2/models/resnet/versions/2/ready", StatusCode::NOT_FOUND)]
        #[case::infer_other("POST", "/v2/models/resnet/versions/2/infer", StatusCode::NOT_FOUND)]
        #[case::metadata_nan("GET", "/v2/models/resnet/versions/abc", StatusCode::BAD_REQUEST)]
        #[case::ready_nan("GET", "/v2/models/resnet/versions/abc/ready", StatusCode::BAD_REQUEST)]
        #[case::infer_nan(
            "POST",
            "/v2/models/resnet/versions/abc/infer",
            StatusCode::BAD_REQUEST
        )]
        #[tokio::test]
        async fn a_version_that_is_not_loaded_is_refused_before_queueing(
            #[case] method: &str,
            #[case] path: &str,
            #[case] expected: StatusCode,
        ) {
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);

            let response = match method {
                "GET" => get(state, path).await,
                _ => post(state, path, request()).await,
            };

            assert_eq!(response.status(), expected);
            let wanted = match expected {
                StatusCode::NOT_FOUND => {
                    "Request for unknown model: 'resnet' version 2 is not found"
                }
                _ => "model version \"abc\" is not a number",
            };
            assert_eq!(json(response).await["error"], wanted);
            assert!(jobs.try_recv().is_err(), "the request was queued");
        }

        #[tokio::test]
        async fn the_loaded_version_is_served_on_every_route() {
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);
            let worker = tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply
                    .send(Ok(crate::engine::InferenceOutput::from_f32s(vec![
                        vec![0.0; 1000],
                    ])))
                    .unwrap();
            });

            let metadata = get(state.clone(), "/v2/models/resnet/versions/1").await;
            let ready = get(state.clone(), "/v2/models/resnet/versions/1/ready").await;
            let infer = post(state, "/v2/models/resnet/versions/1/infer", request()).await;

            worker.await.unwrap();
            assert_eq!(metadata.status(), StatusCode::OK);
            assert_eq!(json(metadata).await["versions"], json!(["1"]));
            assert_eq!(ready.status(), StatusCode::OK);
            assert_eq!(infer.status(), StatusCode::OK);
            assert_eq!(json(infer).await["model_version"], "1");
        }
    }

    mod live {
        use super::get;
        use crate::AppState;
        use crate::model::{Load, Model};
        use axum::http::StatusCode;

        #[tokio::test]
        async fn is_200_while_the_model_is_still_loading() {
            let (model, _jobs) = Model::stub("resnet", Load::Loading);
            let state = AppState::with(vec![model]);

            let response = get(state, "/v2/health/live").await;

            assert_eq!(response.status(), StatusCode::OK);
        }
    }

    mod ready {
        use super::get;
        use crate::AppState;
        use crate::model::{Load, Model, ModelInfo};
        use axum::http::StatusCode;
        use rstest::rstest;

        #[rstest]
        // Deliberate: an empty repository has nothing left to load, so it is ready.
        #[case::no_models(vec![], StatusCode::OK)]
        #[case::all_loaded(
            vec![Load::Loaded(ModelInfo::resnet()), Load::Loaded(ModelInfo::resnet())],
            StatusCode::OK
        )]
        #[case::one_still_loading(
            vec![Load::Loaded(ModelInfo::resnet()), Load::Loading],
            StatusCode::SERVICE_UNAVAILABLE
        )]
        #[case::one_failed(
            vec![Load::Loaded(ModelInfo::resnet()), Load::Failed("bad onnx")],
            StatusCode::OK
        )]
        #[tokio::test]
        async fn waits_until_every_model_has_settled(
            #[case] loads: Vec<Load>,
            #[case] expected: StatusCode,
        ) {
            let (models, _jobs): (Vec<_>, Vec<_>) = loads
                .into_iter()
                .enumerate()
                .map(|(i, load)| Model::stub(&format!("model_{i}"), load))
                .unzip();
            let state = AppState::with(models);

            let response = get(state, "/v2/health/ready").await;

            assert_eq!(response.status(), expected);
        }
    }

    mod server_metadata {
        use super::{get, json};
        use crate::AppState;
        use axum::http::StatusCode;

        #[tokio::test]
        async fn names_the_server_and_advertises_binary_tensor_data() {
            let state = AppState::with(vec![]);

            let response = get(state, "/v2").await;

            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                json(response).await,
                serde_json::json!({
                    "name": "newt",
                    "version": env!("CARGO_PKG_VERSION"),
                    "extensions": ["binary_tensor_data"],
                })
            );
        }
    }

    mod multiple_outputs {
        use super::{bytes, from_le_bytes, json, post};
        use crate::AppState;
        use crate::model::{Load, Model, ModelInfo};
        use axum::http::StatusCode;
        use rstest::rstest;
        use serde_json::{Value, json};

        const IMAGE: usize = 3 * 224 * 224;

        fn marker(name: &str) -> Vec<f32> {
            match name {
                "logits" => vec![1.0; 1000],
                "probs" => vec![2.0; 1000],
                "embedding" => vec![3.0; 512],
                other => panic!("no output {other}"),
            }
        }

        fn resnet_multi() -> AppState {
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet_multi()));
            tokio::spawn(async move {
                while let Some(job) = jobs.recv().await {
                    let tensors = vec![marker("logits"), marker("probs"), marker("embedding")];
                    let _ = job
                        .reply
                        .send(Ok(crate::engine::InferenceOutput::from_f32s(tensors)));
                }
            });
            AppState::with(vec![model])
        }

        fn request(outputs: Option<Value>) -> String {
            let mut body = json!({
                "inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]}],
            });
            if let Some(outputs) = outputs {
                body["outputs"] = outputs;
            }
            body.to_string()
        }

        #[rstest]
        #[case::no_list(None, &["embedding", "logits", "probs"])]
        #[case::empty_list(Some(json!([])), &["embedding", "logits", "probs"])]
        #[case::subset(Some(json!([{"name": "probs"}])), &["probs"])]
        #[case::subset_sorted_by_name(
            Some(json!([{"name": "probs"}, {"name": "embedding"}])),
            &["embedding", "probs"]
        )]
        #[case::duplicates_collapse(Some(json!([{"name": "probs"}, {"name": "probs"}])), &["probs"])]
        #[tokio::test]
        async fn returns_the_requested_outputs_with_their_own_data(
            #[case] outputs: Option<Value>,
            #[case] expected: &[&str],
        ) {
            let response = post(resnet_multi(), "/v2/models/resnet/infer", request(outputs)).await;

            assert_eq!(response.status(), StatusCode::OK);
            let body = json(response).await;
            let names: Vec<&str> = body["outputs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|output| output["name"].as_str().unwrap())
                .collect();
            assert_eq!(names, expected);
            for output in body["outputs"].as_array().unwrap() {
                let name = output["name"].as_str().unwrap();
                assert_eq!(
                    output["data"],
                    json!(marker(name)),
                    "{name} carries the wrong data"
                );
            }
        }

        #[rstest]
        #[case::alone(json!([{"name": "nope"}]))]
        #[case::mixed_with_valid(json!([{"name": "probs"}, {"name": "nope"}]))]
        #[tokio::test]
        async fn an_unknown_output_is_400_like_triton(#[case] outputs: Value) {
            let response = post(
                resnet_multi(),
                "/v2/models/resnet/infer",
                request(Some(outputs)),
            )
            .await;

            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                json(response).await,
                json!({"error": "unexpected inference output 'nope' for model 'resnet'"})
            );
        }

        #[tokio::test]
        async fn each_selected_output_keeps_its_own_encoding() {
            let outputs = json!([
                {"name": "probs", "parameters": {"binary_data": true}},
                {"name": "embedding"},
            ]);

            let response = post(
                resnet_multi(),
                "/v2/models/resnet/infer",
                request(Some(outputs)),
            )
            .await;

            assert_eq!(response.status(), StatusCode::OK);
            let header_len: usize = response.headers()["inference-header-content-length"]
                .to_str()
                .unwrap()
                .parse()
                .unwrap();
            let body = bytes(response).await;
            let head: Value = serde_json::from_slice(&body[..header_len]).unwrap();
            assert_eq!(head["outputs"][0]["name"], "embedding");
            assert_eq!(head["outputs"][0]["data"], json!(marker("embedding")));
            assert_eq!(head["outputs"][1]["name"], "probs");
            assert_eq!(head["outputs"][1]["parameters"]["binary_data_size"], 4000);
            assert_eq!(from_le_bytes(&body[header_len..]), marker("probs"));
        }
    }
}
