use crate::engine::InferError;
use crate::model::TensorInfo;
use crate::tensor::Tensor;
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
    let Some((&n, rest)) = shape.split_first() else {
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
    if n <= 0 || n > max_batch as i64 {
        return Err(InferError::BadRequest(format!(
            "inference request batch-size must be between 1 and {max_batch}, got {n}"
        )));
    }
    Ok(())
}

pub(crate) fn check_raw_input(expected: &TensorInfo, raw: Bytes) -> Result<Tensor, InferError> {
    let input_bytes = 4 * expected.item_len();
    if raw.len() != input_bytes {
        return Err(InferError::BadRequest(format!(
            "expected {input_bytes} bytes, got {}",
            raw.len()
        )));
    }
    Ok(Tensor::from_bytes(raw))
}
