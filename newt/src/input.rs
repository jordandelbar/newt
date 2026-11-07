use crate::engine::{InferError, Tensor};
use crate::model::TensorInfo;

pub(crate) fn single_input<T>(inputs: Vec<T>) -> Result<T, InferError> {
    if inputs.len() != 1 {
        return Err(InferError::BadRequest(
            "expected exactly one input".to_string(),
        ));
    }
    Ok(inputs.into_iter().next().unwrap())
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
