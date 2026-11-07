use axum::response::IntoResponse;

use crate::model::{Model, TensorInfo};

#[derive(serde::Serialize)]
pub(crate) struct ServerMetadata {
    pub(super) name: String,
    pub(super) version: String,
    pub(super) extensions: Vec<String>,
}

#[derive(serde::Serialize)]
pub(crate) struct ErrorBody {
    pub(super) error: String,
}

#[derive(serde::Serialize)]
pub(crate) struct ModelMetadata {
    pub(super) name: String,
    pub(super) versions: Vec<String>,
    pub(super) platform: String,
    pub(super) inputs: Vec<TensorMetadata>,
    pub(super) outputs: Vec<TensorMetadata>,
}

#[derive(serde::Serialize)]
pub(super) struct TensorMetadata {
    pub(super) name: String,
    pub(super) datatype: String,
    pub(super) shape: Vec<i64>,
}

impl From<&TensorInfo> for TensorMetadata {
    fn from(spec: &TensorInfo) -> Self {
        TensorMetadata {
            name: spec.name.to_string(),
            datatype: spec.datatype.to_string(),
            shape: spec.shape.to_vec(),
        }
    }
}

#[derive(serde::Serialize)]
pub(crate) struct ModelInferResponse {
    pub(super) model_name: String,
    pub(super) model_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) id: Option<String>,
    pub(super) outputs: Vec<InferOutputTensor>,
}

#[derive(serde::Serialize)]
pub(super) struct InferOutputTensor {
    pub(super) name: String,
    pub(super) shape: Vec<i64>,
    pub(super) datatype: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) data: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) parameters: Option<OutputTensorParameters>,
}

#[derive(serde::Serialize)]
pub(super) struct OutputTensorParameters {
    pub(super) binary_data_size: usize,
}

pub(crate) enum InferResponse {
    Json(ModelInferResponse),
    Binary(ModelInferResponse, Vec<u8>),
}

impl IntoResponse for InferResponse {
    fn into_response(self) -> axum::response::Response {
        match self {
            InferResponse::Json(body) => axum::Json(body).into_response(),
            InferResponse::Binary(body, bytes) => {
                let mut out = match serde_json::to_vec(&body) {
                    Ok(json) => json,
                    Err(e) => {
                        return crate::engine::InferError::Worker(e.to_string()).into_response();
                    }
                };
                let header_len = out.len();
                out.extend(bytes);
                let headers = [
                    ("inference-header-content-length", header_len.to_string()),
                    ("content-type", "application/octet-stream".to_string()),
                ];
                (headers, out).into_response()
            }
        }
    }
}

pub(super) enum Encoding {
    Json,
    Binary,
}

impl Encoding {
    pub(super) fn encode(
        self,
        model: &Model,
        id: Option<String>,
        logits: Vec<f32>,
        output: &TensorInfo,
    ) -> InferResponse {
        let body = |data: Option<Vec<f32>>, parameters: Option<OutputTensorParameters>| {
            ModelInferResponse {
                model_name: model.name.clone(),
                model_version: model.version.to_string(),
                id,
                outputs: vec![InferOutputTensor {
                    name: output.name.clone(),
                    shape: output.item_shape(),
                    datatype: output.datatype.clone(),
                    data,
                    parameters,
                }],
            }
        };
        match self {
            Encoding::Json => InferResponse::Json(body(Some(logits), None)),
            Encoding::Binary => {
                let bytes: Vec<u8> = logits.iter().flat_map(|f| f.to_le_bytes()).collect();
                let parameters = OutputTensorParameters {
                    binary_data_size: bytes.len(),
                };
                InferResponse::Binary(body(None, Some(parameters)), bytes)
            }
        }
    }
}
