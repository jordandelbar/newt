use crate::engine::InferError;
use crate::model::TensorInfo;
use crate::tensor::{DataType, Tensor};
use bytes::Bytes;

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
    max_batch: usize,
) -> Result<usize, InferError> {
    if name != expected.name {
        return Err(InferError::BadRequest(format!(
            "wrong name. expected {}",
            expected.name
        )));
    }
    if DataType::parse(datatype) != Some(expected.datatype) {
        return Err(InferError::BadRequest(format!(
            "expected datatype {}, got {datatype}",
            expected.datatype.as_str()
        )));
    }
    let Some((&batch_size, rest)) = shape.split_first() else {
        return Err(InferError::BadRequest(format!(
            "unexpected shape for input '{name}', expected {:?}, got {shape:?}",
            expected.shape
        )));
    };
    if rest != &expected.item_shape()[1..] {
        return Err(InferError::BadRequest(format!(
            "unexpected shape for input '{name}', expected {:?}, got {shape:?}",
            expected.shape
        )));
    }
    let batch_size = match usize::try_from(batch_size) {
        Ok(batch_size) if (1..=max_batch).contains(&batch_size) => batch_size,
        _ => {
            return Err(InferError::BadRequest(format!(
                "inference request batch-size must be between 1 and {max_batch}, got {batch_size}"
            )));
        }
    };
    Ok(batch_size)
}

pub(crate) fn check_raw_input(
    expected: &TensorInfo,
    raw: Bytes,
    batch_size: usize,
) -> Result<Tensor, InferError> {
    let input_bytes = batch_size * expected.datatype.size() * expected.item_len();
    if raw.len() != input_bytes {
        return Err(InferError::BadRequest(format!(
            "input byte size mismatch for input '{}', expected {input_bytes}, got {}",
            expected.name,
            raw.len()
        )));
    }
    let mut shape = vec![batch_size];
    shape.extend(expected.shape[1..].iter().map(|&dim| dim as usize));
    Ok(Tensor::from_bytes(raw, shape, expected.datatype))
}

/// `data` holds `len` values already encoded as `expected.datatype`.
pub(crate) fn check_json_input(
    expected: &TensorInfo,
    data: Bytes,
    len: usize,
    batch_size: usize,
) -> Result<Tensor, InferError> {
    if len != batch_size * expected.item_len() {
        return Err(InferError::BadRequest(
            "data length does not match shape".to_string(),
        ));
    }
    let mut shape = vec![batch_size];
    shape.extend(expected.shape[1..].iter().map(|&dim| dim as usize));
    Ok(Tensor::from_bytes(data, shape, expected.datatype))
}
