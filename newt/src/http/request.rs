use axum::body::Bytes;

use super::InferRequest;
use super::response::Encoding;
use crate::engine::InferError;
use crate::model::ModelInfo;
use crate::protocol::{
    check_input, check_json_input, check_raw_input, select_outputs, single_input,
};
use crate::tensor::{DataType, Element, with_element};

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
    fn map_inputs<U>(self, f: impl FnMut(T) -> U) -> WireInferRequest<U> {
        WireInferRequest {
            id: self.id,
            inputs: self.inputs.into_iter().map(f).collect(),
            parameters: self.parameters,
            outputs: self.outputs,
        }
    }

    fn outputs(
        &self,
        model_name: &str,
        info: &ModelInfo,
    ) -> Result<(Vec<usize>, Vec<Encoding>), InferError> {
        let names: Vec<&str> = self
            .outputs
            .iter()
            .flatten()
            .map(|output| output.name.as_str())
            .collect();
        let selected = select_outputs(model_name, info, &names)?;
        let encodings = selected
            .iter()
            .map(|&index| self.encoding(&info.outputs[index].name))
            .collect();
        Ok((selected, encodings))
    }

    fn encoding(&self, output: &str) -> Encoding {
        let default = self.parameters.as_ref().and_then(|p| p.binary_data_output);
        let per_output = self
            .outputs
            .iter()
            .flatten()
            .find(|o| o.name == output)
            .and_then(|o| o.parameters.as_ref().and_then(|p| p.binary_data));

        if per_output.or(default).unwrap_or(false) {
            Encoding::Binary
        } else {
            Encoding::Json
        }
    }
}

#[derive(serde::Deserialize)]
struct WireJsonInputTensor<T> {
    name: String,
    shape: Vec<i64>,
    datatype: String,
    data: Vec<T>,
}

/// A JSON input whose `data` was parsed as the model's datatype and encoded.
pub(super) struct JsonInputTensor {
    name: String,
    shape: Vec<i64>,
    datatype: String,
    data: Bytes,
    len: usize,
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
        datatype: DataType,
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
            None => with_element!(datatype, T => parse_json::<T>(&body)),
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

fn parse_json<T: Element + serde::de::DeserializeOwned>(
    body: &[u8],
) -> Result<WireRequest, InferError> {
    let request: WireInferRequest<WireJsonInputTensor<T>> = serde_json::from_slice(body)
        .map_err(|error| InferError::BadRequest(format!("invalid JSON: {error}")))?;
    Ok(WireRequest::Json(request.map_inputs(|input| {
        JsonInputTensor {
            name: input.name,
            shape: input.shape,
            datatype: input.datatype,
            len: input.data.len(),
            data: T::write(&input.data),
        }
    })))
}

impl InferRequest {
    pub(super) fn from_wire(
        wire: WireRequest,
        model_name: &str,
        info: &ModelInfo,
        max_batch: usize,
    ) -> Result<Self, InferError> {
        let expected = &info.input;
        match wire {
            WireRequest::Json(request) => {
                let (selected, encodings) = request.outputs(model_name, info)?;
                let input = single_input(request.inputs)?;
                let batch_size = check_input(
                    expected,
                    &input.name,
                    &input.datatype,
                    &input.shape,
                    max_batch,
                )?;
                Ok(InferRequest {
                    id: request.id,
                    input: check_json_input(expected, input.data, input.len, batch_size)?,
                    selected,
                    encodings,
                })
            }
            WireRequest::Binary(request, raw) => {
                let (selected, encodings) = request.outputs(model_name, info)?;
                let input = single_input(request.inputs)?;
                let batch_size = check_input(
                    expected,
                    &input.name,
                    &input.datatype,
                    &input.shape,
                    max_batch,
                )?;
                if input.parameters.binary_data_size != raw.len() {
                    return Err(InferError::BadRequest(format!(
                        "binary_data_size is {}, but {} bytes were sent",
                        input.parameters.binary_data_size,
                        raw.len()
                    )));
                }
                Ok(InferRequest {
                    id: request.id,
                    input: check_raw_input(expected, raw, batch_size)?,
                    selected,
                    encodings,
                })
            }
        }
    }
}
