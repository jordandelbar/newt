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
    use axum::body::Body;
    use axum::http::Request;
    use axum::response::Response;
    use tower::ServiceExt;

    async fn send(state: crate::AppState, request: Request<Body>) -> Response {
        crate::app(state).oneshot(request).await.unwrap()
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
            assert_eq!(json(response).await["error"], "unknown model: mobilenet");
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
            info.input.name = "pixels".to_string();
            info.output.shape = vec![-1, 10];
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
            "unknown model: mobilenet"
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
        use crate::engine::Job;
        use crate::model::{Load, Model, ModelInfo};
        use axum::http::StatusCode;
        use rstest::rstest;
        use serde_json::json;
        use tokio::sync::mpsc;

        const IMAGE: usize = 3 * 224 * 224;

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
                assert_eq!(job.tensor, vec![0.0; IMAGE]);
                job.reply.send(Ok(reply)).unwrap();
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
        async fn omits_the_id_when_the_request_has_none() {
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);
            tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply.send(Ok(vec![0.0; 1000])).unwrap();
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
                    let tag = job.tensor[0];
                    job.reply.send(Ok(vec![tag; 1000])).unwrap();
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
            "unknown model: mobilenet"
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

        #[rstest]
        #[case::wrong_input_name(
            json!({"inputs": [{"name": "picture", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]}]}).to_string(),
            "wrong name. expected image"
        )]
        #[case::wrong_datatype(
            json!({"inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP16", "data": vec![0.0; IMAGE]}]}).to_string(),
            "expected datatype FP32, got FP16"
        )]
        #[case::wrong_shape(
            json!({"inputs": [{"name": "image", "shape": [1, 224, 224, 3], "datatype": "FP32", "data": vec![0.0; IMAGE]}]}).to_string(),
            "wrong shape"
        )]
        #[case::batch_of_two(
            json!({"inputs": [{"name": "image", "shape": [2, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; 2 * IMAGE]}]}).to_string(),
            "wrong shape"
        )]
        #[case::data_shorter_than_shape(
            json!({"inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE - 1]}]}).to_string(),
            "data length does not match shape"
        )]
        #[case::two_inputs(
            json!({"inputs": [
                {"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]},
                {"name": "extra", "shape": [1], "datatype": "FP32", "data": [0.0]},
            ]}).to_string(),
            "expected exactly one input"
        )]
        #[case::no_inputs(json!({"inputs": []}).to_string(), "expected exactly one input")]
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

        enum Worker {
            IsGone,
            IsBusy,
            Fails(&'static str),
            DropsTheReply,
            Stalls,
        }

        impl Worker {
            fn start(
                self,
                model: &Model,
                mut jobs: mpsc::Receiver<Job>,
            ) -> tokio::task::JoinHandle<()> {
                match self {
                    Worker::IsGone => {
                        drop(jobs);
                        tokio::spawn(async {})
                    }
                    Worker::IsBusy => {
                        while model.job_tx.try_send(parked_job()).is_ok() {}
                        tokio::spawn(async move {
                            let _jobs = jobs;
                            std::future::pending::<()>().await;
                        })
                    }
                    Worker::Fails(reason) => tokio::spawn(async move {
                        let job = jobs.recv().await.unwrap();
                        job.reply.send(Err(reason.to_string())).unwrap();
                    }),
                    Worker::DropsTheReply => tokio::spawn(async move {
                        drop(jobs.recv().await.unwrap());
                    }),
                    Worker::Stalls => tokio::spawn(async move {
                        let _job = jobs.recv().await.unwrap();
                        std::future::pending::<()>().await;
                    }),
                }
            }
        }

        fn parked_job() -> Job {
            let (reply, _) = tokio::sync::oneshot::channel();
            let now = std::time::Instant::now();
            Job {
                reply,
                tensor: vec![],
                deadline: now + std::time::Duration::from_secs(30),
                admission_timestamp: now,
            }
        }

        #[rstest]
        #[case::worker_is_gone(
            Worker::IsGone,
            StatusCode::SERVICE_UNAVAILABLE,
            "worker unavailable"
        )]
        #[case::queue_is_full(Worker::IsBusy, StatusCode::TOO_MANY_REQUESTS, "queue is full")]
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
                assert_eq!(job.tensor, expected);
                job.reply.send(Ok(vec![0.0; 1000])).unwrap();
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

        #[rstest]
        #[case::header_past_the_body(
            head(4 * IMAGE),
            vec![0; 4 * IMAGE],
            Some("100000000"),
            "header length exceeds body"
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
            "expected 602112 bytes, got 602108"
        )]
        #[case::announced_size_is_not_one_image(
            head(4 * IMAGE - 4),
            vec![0; 4 * IMAGE - 4],
            None,
            "binary_data_size must match the shape"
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

        fn valid_request_with(field: &str, value: Value) -> String {
            let mut request = json!({
                "inputs": [{"name": "image", "shape": [1, 3, 224, 224], "datatype": "FP32", "data": vec![0.0; IMAGE]}],
            });
            request[field] = value;
            request.to_string()
        }

        #[rstest]
        #[case::every_output_binary("parameters", json!({"binary_data_output": true}))]
        #[case::our_output_binary(
            "outputs",
            json!([{"name": "logits", "parameters": {"binary_data": true}}])
        )]
        #[tokio::test]
        async fn is_the_raw_logits_after_the_json_head(#[case] field: &str, #[case] value: Value) {
            let logits: Vec<f32> = (0..1000).map(|i| i as f32).collect();
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);
            let reply = logits.clone();
            tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply.send(Ok(reply)).unwrap();
            });

            let response = post(
                state,
                "/v2/models/resnet/infer",
                valid_request_with(field, value),
            )
            .await;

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
        #[case::every_output_not_binary("parameters", json!({"binary_data_output": false}))]
        #[case::our_output_not_binary(
            "outputs",
            json!([{"name": "logits", "parameters": {"binary_data": false}}])
        )]
        #[case::our_output_without_parameters("outputs", json!([{"name": "logits"}]))]
        #[case::another_output_binary(
            "outputs",
            json!([{"name": "other", "parameters": {"binary_data": true}}])
        )]
        #[tokio::test]
        async fn stays_json_unless_our_output_is_asked_as_binary(
            #[case] field: &str,
            #[case] value: Value,
        ) {
            let (model, mut jobs) = Model::stub("resnet", Load::Loaded(ModelInfo::resnet()));
            let state = AppState::with(vec![model]);
            tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply.send(Ok(vec![0.0; 1000])).unwrap();
            });

            let response = post(
                state,
                "/v2/models/resnet/infer",
                valid_request_with(field, value),
            )
            .await;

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
            info.input.name = "input".to_string();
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
                job.reply.send(Ok(vec![0.0; 1000])).unwrap();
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
                assert_eq!(job.tensor.len(), 784);
                job.reply.send(Ok(reply)).unwrap();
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
                job.reply.send(Ok(reply)).unwrap();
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

    mod model_driven {

        use crate::grpc::Service;
        use crate::grpc::proto::{
            self, grpc_inference_service_client::GrpcInferenceServiceClient,
            grpc_inference_service_server::GrpcInferenceServiceServer,
        };
        use tokio::sync::mpsc;

        const PIXELS: usize = 784;
        const CLASSES: usize = 10;

        fn state(sender: mpsc::Sender<crate::engine::Job>) -> crate::AppState {
            crate::test_support::single_model_state(
                sender,
                std::sync::OnceLock::from(crate::model::ModelInfo::mnist()),
            )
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
            let info = crate::model::ModelInfo::mnist();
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
