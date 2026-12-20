use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, StatusCode},
    middleware,
    response::{IntoResponse, Response},
};
use half::{bf16, f16};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::{
    AppState, EXTENSIONS, SERVER_NAME, SERVER_VERSION,
    engine::{InferError, submit},
    metrics,
    registry::IndexEntry,
    repository::{effective_config, to_json},
    tensor::{Element, Tensor},
};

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

pub(crate) fn app(state: AppState, max_request_bytes: usize) -> Router {
    use axum::routing::{get, post};
    Router::new()
        .route("/v2/models/{name}/infer", post(model_infer))
        .route(
            "/v2/models/{name}/versions/{version}/infer",
            post(model_infer),
        )
        .layer(middleware::from_fn(metrics::count_requests))
        .route("/metrics", get(metrics::metrics))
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
        .layer(DefaultBodyLimit::max(max_request_bytes))
        .with_state(state)
}

#[derive(Deserialize)]
pub(crate) struct ModelPath {
    name: String,
    #[serde(default)]
    version: String,
}

pub(crate) async fn ready(State(state): State<AppState>) -> StatusCode {
    if state.models.all_ready() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

pub(crate) async fn live() -> StatusCode {
    StatusCode::OK
}

pub(crate) async fn server_metadata() -> Json<ServerMetadata> {
    let server_metadata = ServerMetadata {
        name: SERVER_NAME.to_string(),
        version: SERVER_VERSION.to_string(),
        extensions: EXTENSIONS.iter().map(|e| e.to_string()).collect(),
    };
    Json(server_metadata)
}

pub(crate) async fn model_metadata(
    State(state): State<AppState>,
    Path(path): Path<ModelPath>,
) -> Result<Json<ModelMetadata>, InferError> {
    let model = state.models.find(&path.name, &path.version)?;
    let info = model.ready_info()?;
    Ok(Json(ModelMetadata {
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
    state: State<AppState>,
    Path(path): Path<ModelPath>,
) -> Result<StatusCode, InferError> {
    let model = state.models.find(&path.name, &path.version)?;
    if model.ready_info().is_ok() {
        Ok(StatusCode::OK)
    } else {
        Ok(StatusCode::SERVICE_UNAVAILABLE)
    }
}

pub(crate) async fn model_config(
    State(state): State<AppState>,
    Path(path): Path<ModelPath>,
) -> Result<Json<serde_json::Value>, InferError> {
    let model = state.models.find(&path.name, &path.version)?;
    let info = model.ready_info()?;
    let config = effective_config(&model.config, &model.settings, info);
    Ok(Json(to_json(&config)))
}

struct InferRequest {
    id: Option<String>,
    inputs: Vec<Tensor>,
    batch_size: usize,
    selected: Vec<usize>,
    encodings: Vec<Encoding>,
}

impl IntoResponse for InferError {
    fn into_response(self) -> Response {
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
            InferError::ShuttingDown => StatusCode::SERVICE_UNAVAILABLE,
        };
        (status, Json(ErrorBody { error })).into_response()
    }
}

pub(crate) async fn model_infer(
    State(app_state): State<AppState>,
    Path(path): Path<ModelPath>,
    headers: HeaderMap,
    body: Bytes,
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
    headers: HeaderMap,
    body: Bytes,
) -> Result<response::InferResponse, InferError> {
    let model = app_state.models.find(&path.name, &path.version)?;
    let info = model.ready_info()?;
    let request = InferRequest::from_wire(WireRequest::parse(&headers, body)?, &model)?;
    let batch_size = request.batch_size;
    let result = submit(
        &model.queue,
        request.inputs,
        batch_size,
        model.settings.timeout,
    )
    .await?;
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
    State(state): State<AppState>,
) -> Result<Json<Vec<IndexEntry>>, InferError> {
    state.models.index().map(Json).map_err(InferError::Worker)
}

pub(crate) async fn repository_load(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<StatusCode, InferError> {
    state.models.load(&name).await?;
    Ok(StatusCode::OK)
}

pub(crate) async fn repository_unload(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<StatusCode, InferError> {
    state
        .models
        .unload(&name)
        .await
        .map_err(InferError::BadRequest)?;
    Ok(StatusCode::OK)
}

#[cfg(test)]
mod tests;
