use std::collections::HashMap;

use crate::engine::InferError;
use crate::model::TensorInfo;
use crate::tensor::{DataType, Tensor};
use bytes::Bytes;

fn bad(message: String) -> InferError {
    InferError::BadRequest(message)
}

fn quoted(names: &[&str]) -> String {
    let names: Vec<String> = names.iter().map(|name| format!("'{name}'")).collect();
    format!("[{}]", names.join(","))
}

fn dims(shape: &[i64]) -> String {
    let dims: Vec<String> = shape.iter().map(i64::to_string).collect();
    format!("[{}]", dims.join(","))
}

pub(crate) fn order_input<T>(
    model: &str,
    declared: &[TensorInfo],
    inputs: Vec<T>,
    name: impl Fn(&T) -> &str,
) -> Result<Vec<T>, InferError> {
    let mut names = Vec::with_capacity(inputs.len());
    let mut map: HashMap<String, T> = HashMap::new();
    for item in inputs {
        let key = name(&item).to_string();
        if map.contains_key(&key) {
            return Err(bad(format!("input '{key}' already exists in request")));
        }
        names.push(key.clone());
        map.insert(key, item);
    }
    let is_declared = |name: &str| declared.iter().any(|spec| spec.name == name);
    if map.len() != declared.len() {
        let got: Vec<&str> = names.iter().map(String::as_str).collect();
        let missing: Vec<&str> = declared
            .iter()
            .map(|spec| spec.name.as_str())
            .filter(|n| !map.contains_key(*n))
            .collect();
        return Err(bad(format!(
            "expected {} inputs but got {} inputs for model '{model}'. Got input(s) {}, but missing required input(s) {}. Please provide all required input(s).",
            declared.len(),
            map.len(),
            quoted(&got),
            quoted(&missing),
        )));
    }
    if let Some(unknown) = names.iter().find(|name| !is_declared(name)) {
        return Err(bad(format!(
            "unexpected inference input '{unknown}' for model '{model}'"
        )));
    }
    Ok(declared
        .iter()
        .filter_map(|spec| map.remove(spec.name.as_str()))
        .collect())
}

pub(crate) fn check_batch<'a>(
    model: &str,
    inputs: impl IntoIterator<Item = (&'a str, &'a [i64])>,
    max_batch: usize,
) -> Result<usize, InferError> {
    let mut first = None;
    for (name, shape) in inputs {
        let Some(&batch) = shape.first() else {
            return Err(bad(format!(
                "input '{name}' has no shape but model requires batch dimension for '{model}'"
            )));
        };
        match first {
            None => first = Some(batch),
            Some(expected) if batch != expected => {
                return Err(bad(format!(
                    "input '{name}' batch size does not match other inputs for '{model}'"
                )));
            }
            Some(_) => {}
        }
    }
    let batch = first.unwrap_or(0);
    if batch > max_batch as i64 {
        return Err(bad(format!(
            "inference request batch-size must be <= {max_batch} for '{model}'"
        )));
    }
    match usize::try_from(batch) {
        Ok(batch) if batch >= 1 => Ok(batch),
        _ => Err(bad(format!(
            "inference request batch-size must be >= 1 for '{model}'"
        ))),
    }
}

pub(crate) fn check_input(
    model: &str,
    expected: &TensorInfo,
    datatype: &str,
    shape: &[i64],
) -> Result<(), InferError> {
    let name = &expected.name;
    if DataType::parse(datatype) != Some(expected.datatype) {
        return Err(bad(format!(
            "inference input '{name}' data-type is '{datatype}', but model '{model}' expects '{}'",
            expected.datatype.as_str()
        )));
    }
    if shape[1..] != expected.shape[1..] {
        return Err(bad(format!(
            "unexpected shape for input '{name}' for model '{model}'. Expected {}, got {}. NOTE: Setting a non-zero max_batch_size in the model config requires a batch dimension to be prepended to each input shape. If you want to specify the full shape including the batch dim in your input dims config, try setting max_batch_size to zero. See the model configuration docs for more info on max_batch_size.",
            dims(&expected.shape),
            dims(shape)
        )));
    }
    Ok(())
}

fn tensor(expected: &TensorInfo, data: Bytes, batch_size: usize) -> Tensor {
    let mut shape = vec![batch_size];
    shape.extend(expected.shape[1..].iter().map(|&dim| dim as usize));
    Tensor::from_bytes(data, shape, expected.datatype)
}

pub(crate) fn check_raw_input(
    model: &str,
    expected: &TensorInfo,
    raw: Bytes,
    batch_size: usize,
) -> Result<Tensor, InferError> {
    let input_bytes = batch_size * expected.datatype.size() * expected.item_len();
    if raw.len() != input_bytes {
        return Err(bad(format!(
            "input byte size mismatch for input '{}' for model '{model}'. Expected {input_bytes}, got {}",
            expected.name,
            raw.len()
        )));
    }
    Ok(tensor(expected, raw, batch_size))
}

pub(crate) fn check_json_input(
    expected: &TensorInfo,
    data: Bytes,
    len: usize,
    batch_size: usize,
) -> Result<Tensor, InferError> {
    if len != batch_size * expected.item_len() {
        return Err(bad(
            "Unable to parse 'data': Shape does not match true shape of 'data' field".to_string(),
        ));
    }
    Ok(tensor(expected, data, batch_size))
}

#[cfg(test)]
mod tests {
    use super::{check_batch, order_input};
    use crate::engine::InferError;
    use crate::model::TensorInfo;
    use crate::tensor::DataType;
    use rstest::rstest;

    fn declared(names: &[&str]) -> Vec<TensorInfo> {
        names
            .iter()
            .map(|&name| TensorInfo {
                name: name.to_string(),
                datatype: DataType::Fp32,
                shape: vec![-1, 4],
            })
            .collect()
    }

    /// Each request input is (name, payload) so the test can see which item came back where.
    fn order(model: &[&str], request: &[(&'static str, u8)]) -> Result<Vec<u8>, InferError> {
        order_input("m", &declared(model), request.to_vec(), |(name, _)| name)
            .map(|items| items.into_iter().map(|(_, payload)| payload).collect())
    }

    fn bad_request<T: std::fmt::Debug>(result: Result<T, InferError>) -> String {
        match result {
            Err(InferError::BadRequest(message)) => message,
            other => panic!("expected a bad request, got {other:?}"),
        }
    }

    #[rstest]
    #[case::single(&["image"], &[("image", 1)], vec![1])]
    #[case::declared_order(&["ids", "mask"], &[("ids", 1), ("mask", 2)], vec![1, 2])]
    #[case::reordered(&["ids", "mask"], &[("mask", 2), ("ids", 1)], vec![1, 2])]
    fn returns_inputs_in_declared_order(
        #[case] model: &[&str],
        #[case] request: &[(&'static str, u8)],
        #[case] expected: Vec<u8>,
    ) {
        assert_eq!(order(model, request).unwrap(), expected);
    }

    #[test]
    fn rejects_a_duplicate_name() {
        let message = bad_request(order(&["ids", "mask"], &[("ids", 1), ("ids", 2)]));
        assert_eq!(message, "input 'ids' already exists in request");
    }

    #[rstest]
    #[case::missing_one(&["ids", "mask"], &[("ids", 1)], "expected 2 inputs but got 1 inputs for model 'm'. Got input(s) ['ids'], but missing required input(s) ['mask']. Please provide all required input(s).")]
    #[case::one_too_many(&["ids"], &[("mask", 2), ("ids", 1)], "expected 1 inputs but got 2 inputs for model 'm'. Got input(s) ['mask','ids'], but missing required input(s) []. Please provide all required input(s).")]
    #[case::empty(&["ids"], &[], "expected 1 inputs but got 0 inputs for model 'm'. Got input(s) [], but missing required input(s) ['ids']. Please provide all required input(s).")]
    fn rejects_the_wrong_number_of_inputs(
        #[case] model: &[&str],
        #[case] request: &[(&'static str, u8)],
        #[case] expected: &str,
    ) {
        assert_eq!(bad_request(order(model, request)), expected);
    }

    #[test]
    fn names_the_first_unknown_input_in_request_order() {
        let message = bad_request(order(&["ids", "mask"], &[("typo", 2), ("ids", 1)]));
        assert_eq!(message, "unexpected inference input 'typo' for model 'm'");
    }

    #[rstest]
    #[case::one_input(&[("ids", &[3, 4][..])], 3)]
    #[case::same_batch(&[("ids", &[2, 4][..]), ("mask", &[2, 1][..])], 2)]
    #[case::max_batch(&[("ids", &[8, 4][..])], 8)]
    fn returns_the_batch_inputs_agree_on(#[case] inputs: &[(&str, &[i64])], #[case] batch: usize) {
        assert_eq!(check_batch("m", inputs.iter().copied(), 8).unwrap(), batch);
    }

    #[rstest]
    #[case::later_input_differs(
        &[("ids", &[2, 4][..]), ("mask", &[2, 4][..]), ("scale", &[9, 1][..])],
        "input 'scale' batch size does not match other inputs for 'm'"
    )]
    #[case::no_shape(
        &[("ids", &[2, 4][..]), ("mask", &[][..])],
        "input 'mask' has no shape but model requires batch dimension for 'm'"
    )]
    #[case::above_max(&[("ids", &[9, 4][..])], "inference request batch-size must be <= 8 for 'm'")]
    #[case::zero(&[("ids", &[0, 4][..])], "inference request batch-size must be >= 1 for 'm'")]
    #[case::negative(&[("ids", &[-1, 4][..])], "inference request batch-size must be >= 1 for 'm'")]
    fn rejects_a_batch_the_inputs_cannot_share(
        #[case] inputs: &[(&str, &[i64])],
        #[case] expected: &str,
    ) {
        assert_eq!(
            bad_request(check_batch("m", inputs.iter().copied(), 8)),
            expected
        );
    }
}
