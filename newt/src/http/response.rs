use axum::response::IntoResponse;

use crate::{
    engine::{InferError, InferenceOutput},
    model::{Model, TensorInfo},
    tensor::{Element, Tensor, with_element},
};

use super::JsonElement;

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
            datatype: spec.datatype.as_str().to_string(),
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
    pub(super) data: Option<JsonData>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) parameters: Option<OutputTensorParameters>,
}

pub(super) struct JsonData(Tensor);

impl serde::Serialize for JsonData {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        with_element!(self.0.datatype(), T => {
            let mut values: Vec<T> = Vec::new();
            T::read(self.0.as_bytes(), &mut values);
            let json: Vec<_> = values.into_iter().map(T::to_json).collect();
            serde::Serialize::serialize(&json, serializer)
        })
    }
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

impl InferResponse {
    pub(super) fn from_inference(
        model: &Model,
        id: Option<String>,
        result: InferenceOutput,
        outputs: &[TensorInfo],
        selected: &[usize],
        encodings: &[Encoding],
        batch_size: usize,
    ) -> Result<Self, InferError> {
        if result.tensors.len() != outputs.len() || encodings.len() != selected.len() {
            return Err(InferError::Worker(
                "output values, metadata, and encodings must have matching counts".to_string(),
            ));
        }
        let mut response_outputs = Vec::with_capacity(outputs.len());
        let mut binary_data = Vec::new();
        let mut has_binary = false;

        for (&index, encoding) in selected.iter().zip(encodings) {
            let tensor = &result.tensors[index];
            let output_info = &outputs[index];
            let (data, parameters) = match encoding {
                Encoding::Json => (Some(JsonData(tensor.clone())), None),
                Encoding::Binary => {
                    has_binary = true;
                    let start = binary_data.len();
                    binary_data.extend_from_slice(tensor.as_bytes());
                    (
                        None,
                        Some(OutputTensorParameters {
                            binary_data_size: binary_data.len() - start,
                        }),
                    )
                }
            };
            response_outputs.push(InferOutputTensor {
                name: output_info.name.clone(),
                shape: {
                    let mut shape = output_info.item_shape();
                    shape[0] = batch_size as i64;
                    shape
                },
                datatype: output_info.datatype.as_str().to_string(),
                data,
                parameters,
            })
        }
        let body = ModelInferResponse {
            model_name: model.name.clone(),
            model_version: model.version.to_string(),
            id,
            outputs: response_outputs,
        };

        Ok(if has_binary {
            InferResponse::Binary(body, binary_data)
        } else {
            InferResponse::Json(body)
        })
    }
}
