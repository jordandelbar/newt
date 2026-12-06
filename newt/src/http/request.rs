use axum::body::Bytes;

use super::{InferRequest, JsonElement, response::Encoding};

use crate::{
    engine::InferError,
    model::{ModelInfo, TensorInfo},
    protocol::{
        check_batch, check_input, check_json_input, check_raw_input, order_input, select_outputs,
    },
    tensor::with_element,
};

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
struct JsonInputTensor<D> {
    name: String,
    shape: Vec<i64>,
    datatype: String,
    data: D,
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

type BinaryRequest = WireInferRequest<BinaryInputTensor>;

pub(super) enum WireRequest {
    Json(Bytes),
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
            None => Ok(WireRequest::Json(body)),
            Some(n) if n <= body.len() => {
                let head = body.split_to(n);
                let request: BinaryRequest = serde_json::from_slice(&head)
                    .map_err(|error| InferError::BadRequest(format!("invalid JSON: {error}")))?;
                Ok(WireRequest::Binary(request, body))
            }
            Some(n) => Err(InferError::BadRequest(format!(
                "inference header size should be in range (0, {}), got: {n}",
                body.len()
            ))),
        }
    }
}

fn invalid_json(error: serde_json::Error) -> InferError {
    InferError::BadRequest(format!("invalid JSON: {error}"))
}

fn encode_json<T: JsonElement>(values: Vec<T::Json>) -> (Bytes, usize) {
    let values: Vec<T> = values.into_iter().map(T::from_json).collect();
    (T::write(&values), values.len())
}

fn decode_json<T: JsonElement>(
    data: &serde_json::value::RawValue,
) -> Result<(Bytes, usize), InferError> {
    let values: Vec<T::Json> = serde_json::from_str(data.get()).map_err(invalid_json)?;
    Ok(encode_json::<T>(values))
}

fn json_request<'a, D: serde::Deserialize<'a>>(
    body: &'a [u8],
    model_name: &str,
    info: &ModelInfo,
    max_batch: usize,
    decode: impl Fn(&TensorInfo, D) -> Result<(Bytes, usize), InferError>,
) -> Result<InferRequest, InferError> {
    let request: WireInferRequest<JsonInputTensor<D>> =
        serde_json::from_slice(body).map_err(invalid_json)?;
    let (selected, encodings) = request.outputs(model_name, info)?;
    let ordered = order_input(model_name, &info.inputs, request.inputs, |input| {
        &input.name
    })?;
    let batch_size = check_batch(
        model_name,
        ordered
            .iter()
            .map(|input| (input.name.as_str(), input.shape.as_slice())),
        max_batch,
    )?;
    let mut inputs = Vec::with_capacity(ordered.len());
    for (expected, input) in info.inputs.iter().zip(ordered) {
        let shape = check_input(model_name, expected, &input.datatype, &input.shape)?;
        let (data, len) = decode(expected, input.data)?;
        inputs.push(check_json_input(expected, data, len, shape)?);
    }
    Ok(InferRequest {
        id: request.id,
        inputs,
        batch_size,
        selected,
        encodings,
    })
}

impl InferRequest {
    pub(super) fn from_wire(
        wire: WireRequest,
        model_name: &str,
        info: &ModelInfo,
        max_batch: usize,
    ) -> Result<Self, InferError> {
        match wire {
            WireRequest::Json(body) => {
                let first = info.inputs[0].datatype;
                if info.inputs.iter().all(|input| input.datatype == first) {
                    with_element!(first, T => json_request(&body, model_name, info, max_batch, |_, values| Ok(encode_json::<T>(values))))
                } else {
                    json_request(
                        &body,
                        model_name,
                        info,
                        max_batch,
                        |expected, data: &serde_json::value::RawValue| with_element!(expected.datatype, T => decode_json::<T>(data)),
                    )
                }
            }
            WireRequest::Binary(request, raw) => {
                let (selected, encodings) = request.outputs(model_name, info)?;
                let mut rest = raw;
                let mut pairs = Vec::with_capacity(request.inputs.len());
                for input in request.inputs {
                    let size = input.parameters.binary_data_size;
                    if size > rest.len() {
                        return Err(InferError::BadRequest(format!(
                            "unexpected size for input '{}', expecting {} additional bytes for model '{model_name}'",
                            input.name,
                            size - rest.len()
                        )));
                    }
                    let bytes = rest.split_to(size);
                    pairs.push((input, bytes));
                }
                if !rest.is_empty() {
                    return Err(InferError::BadRequest(format!(
                        "unexpected additional input data for model '{model_name}'"
                    )));
                }
                let ordered =
                    order_input(model_name, &info.inputs, pairs, |(input, _)| &input.name)?;
                let batch_size = check_batch(
                    model_name,
                    ordered
                        .iter()
                        .map(|(input, _)| (input.name.as_str(), input.shape.as_slice())),
                    max_batch,
                )?;
                let mut inputs = Vec::with_capacity(ordered.len());
                for (expected, (input, bytes)) in info.inputs.iter().zip(ordered) {
                    let shape = check_input(model_name, expected, &input.datatype, &input.shape)?;
                    inputs.push(check_raw_input(model_name, expected, bytes, shape)?);
                }
                Ok(InferRequest {
                    id: request.id,
                    inputs,
                    batch_size,
                    selected,
                    encodings,
                })
            }
        }
    }
}
