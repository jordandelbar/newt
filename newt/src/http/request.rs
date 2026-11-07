use axum::body::Bytes;

use super::InferRequest;
use super::response::Encoding;
use crate::engine::InferError;
use crate::input::{check_input, decode_image, single_input};
use crate::model::ModelInfo;

#[derive(serde::Deserialize)]
struct RequestParameters {
    binary_data_output: Option<bool>,
}

#[derive(serde::Deserialize)]
struct RequestedOutput {
    name: String,
    parameters: Option<OutputParameters>,
}

#[derive(serde::Deserialize)]
struct OutputParameters {
    binary_data: Option<bool>,
}

#[derive(serde::Deserialize)]
pub(super) struct WireInferRequest<T> {
    id: Option<String>,
    inputs: Vec<T>,
    parameters: Option<RequestParameters>,
    outputs: Option<Vec<RequestedOutput>>,
}

impl<T> WireInferRequest<T> {
    fn encoding(&self, output: &str) -> Encoding {
        let all_binary = self.parameters.as_ref().and_then(|p| p.binary_data_output) == Some(true);

        let logits_binary = self.outputs.iter().flatten().any(|o| {
            o.name == output && o.parameters.as_ref().and_then(|p| p.binary_data) == Some(true)
        });

        if all_binary || logits_binary {
            Encoding::Binary
        } else {
            Encoding::Json
        }
    }
}

#[derive(serde::Deserialize)]
pub(super) struct JsonInputTensor {
    name: String,
    shape: Vec<i64>,
    datatype: String,
    data: Vec<f32>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BinaryInputTensor {
    name: String,
    shape: Vec<i64>,
    datatype: String,
    parameters: BinaryParameters,
}

#[derive(serde::Deserialize)]
struct BinaryParameters {
    binary_data_size: usize,
}

type JsonRequest = WireInferRequest<JsonInputTensor>;
type BinaryRequest = WireInferRequest<BinaryInputTensor>;

pub(super) enum WireRequest {
    Json(JsonRequest),
    Binary(BinaryRequest, Bytes),
}

impl WireRequest {
    pub(super) fn parse(
        headers: &axum::http::HeaderMap,
        mut body: Bytes,
    ) -> Result<Self, InferError> {
        let n: Option<usize> = match headers.get("Inference-Header-Content-Length") {
            None => None,
            Some(value) => Some(
                value
                    .to_str()
                    .ok()
                    .and_then(|text| text.parse().ok())
                    .ok_or_else(|| {
                        InferError::BadRequest(
                            "invalid Inference-Header-Content-Length".to_string(),
                        )
                    })?,
            ),
        };

        match n {
            None => {
                let request: JsonRequest = serde_json::from_slice(&body)
                    .map_err(|error| InferError::BadRequest(format!("invalid JSON: {error}")))?;
                Ok(WireRequest::Json(request))
            }
            Some(n) if n <= body.len() => {
                let head = body.split_to(n);
                let request: BinaryRequest = serde_json::from_slice(&head)
                    .map_err(|error| InferError::BadRequest(format!("invalid JSON: {error}")))?;
                Ok(WireRequest::Binary(request, body))
            }
            Some(_) => Err(InferError::BadRequest(
                "header length exceeds body".to_string(),
            )),
        }
    }
}

impl InferRequest {
    pub(super) fn from_wire(wire: WireRequest, info: &ModelInfo) -> Result<Self, InferError> {
        let expected = &info.input;
        match wire {
            WireRequest::Json(request) => {
                let encodings = info
                    .outputs
                    .iter()
                    .map(|output_info| request.encoding(&output_info.name))
                    .collect();
                let input = single_input(request.inputs)?;
                check_input(expected, &input.name, &input.datatype, &input.shape)?;
                if input.data.len() != expected.item_len() {
                    return Err(InferError::BadRequest(
                        "data length does not match shape".to_string(),
                    ));
                }
                Ok(InferRequest {
                    id: request.id,
                    image: input.data,
                    encodings,
                })
            }
            WireRequest::Binary(request, raw) => {
                let encodings = info
                    .outputs
                    .iter()
                    .map(|output_info| request.encoding(&output_info.name))
                    .collect();
                let input = single_input(request.inputs)?;
                check_input(expected, &input.name, &input.datatype, &input.shape)?;
                if input.parameters.binary_data_size != 4 * expected.item_len() {
                    return Err(InferError::BadRequest(
                        "binary_data_size must match the shape".to_string(),
                    ));
                }
                let image = decode_image(expected, &raw)?;
                Ok(InferRequest {
                    id: request.id,
                    image,
                    encodings,
                })
            }
        }
    }
}
