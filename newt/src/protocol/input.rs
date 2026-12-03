use std::collections::HashMap;

use crate::engine::InferError;
use crate::model::TensorInfo;
use crate::tensor::{DataType, Tensor};
use bytes::Bytes;

pub(crate) fn order_input<T>(
    declared: &[TensorInfo],
    inputs: Vec<T>,
    name: impl Fn(&T) -> &str,
) -> Result<Vec<T>, InferError> {
    let mut map: HashMap<String, T> = HashMap::new();
    for item in inputs {
        let key = name(&item).to_string();
        if map.insert(key.clone(), item).is_some() {
            return Err(InferError::BadRequest(format!(
                "input '{key}' already exists in request"
            )));
        }
    }
    if map.len() != declared.len() {
        let got: Vec<&str> = map.keys().map(String::as_str).collect();
        let missing: Vec<&str> = declared
            .iter()
            .map(|spec| spec.name.as_str())
            .filter(|n| !map.contains_key(*n))
            .collect();
        return Err(InferError::BadRequest(format!(
            "expected {} inputs but got {} inputs. Got input(s) {got:?}, but missing required input(s) {missing:?}. Please provide all required input(s).",
            declared.len(),
            map.len(),
        )));
    }
    let mut ordered = Vec::with_capacity(declared.len());
    for spec in declared {
        match map.remove(spec.name.as_str()) {
            Some(item) => ordered.push(item),
            None => {
                return Err(InferError::BadRequest(format!(
                    "unexpected inference input {:?}",
                    map.keys().collect::<Vec<_>>()
                )));
            }
        }
    }
    Ok(ordered)
}

pub(crate) fn check_same_batch<'a>(
    inputs: impl IntoIterator<Item = (&'a str, &'a [i64])>,
) -> Result<(), InferError> {
    let mut first = None;
    for (name, shape) in inputs {
        let Some(&batch) = shape.first() else {
            continue;
        };
        match first {
            None => first = Some(batch),
            Some(expected) if batch != expected => {
                return Err(InferError::BadRequest(format!(
                    "input '{name}' batch size does not match other inputs"
                )));
            }
            Some(_) => {}
        }
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::{check_same_batch, order_input};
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
        order_input(&declared(model), request.to_vec(), |(name, _)| name)
            .map(|items| items.into_iter().map(|(_, payload)| payload).collect())
    }

    fn bad_request(result: Result<Vec<u8>, InferError>) -> String {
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
    #[case::missing_one(&["ids", "mask"], &[("ids", 1)], "expected 2 inputs but got 1 inputs", r#"missing required input(s) ["mask"]"#)]
    #[case::one_too_many(&["ids"], &[("ids", 1), ("mask", 2)], "expected 1 inputs but got 2 inputs", "missing required input(s) []")]
    #[case::empty(&["ids"], &[], "expected 1 inputs but got 0 inputs", r#"missing required input(s) ["ids"]"#)]
    fn rejects_the_wrong_number_of_inputs(
        #[case] model: &[&str],
        #[case] request: &[(&'static str, u8)],
        #[case] count: &str,
        #[case] missing: &str,
    ) {
        let message = bad_request(order(model, request));
        assert!(message.starts_with(count), "{message}");
        assert!(message.contains(missing), "{message}");
    }

    #[rstest]
    #[case::one_input(&[("ids", &[3, 4][..])])]
    #[case::same_batch(&[("ids", &[2, 4][..]), ("mask", &[2, 4][..])])]
    #[case::no_dims_left_to_check_input(&[("ids", &[2, 4][..]), ("mask", &[][..])])]
    fn accepts_inputs_that_agree_on_the_batch(#[case] inputs: &[(&str, &[i64])]) {
        assert!(check_same_batch(inputs.iter().copied()).is_ok());
    }

    #[test]
    fn rejects_the_first_input_whose_batch_differs() {
        let inputs = [
            ("ids", &[2, 4][..]),
            ("mask", &[2, 4][..]),
            ("scale", &[9, 1][..]),
        ];
        let message = match check_same_batch(inputs) {
            Err(InferError::BadRequest(message)) => message,
            other => panic!("expected a bad request, got {other:?}"),
        };
        assert_eq!(
            message,
            "input 'scale' batch size does not match other inputs"
        );
    }

    #[test]
    fn rejects_an_unknown_name_when_the_count_matches() {
        let message = bad_request(order(&["ids", "mask"], &[("ids", 1), ("typo", 2)]));
        assert!(
            message.starts_with("unexpected inference input"),
            "{message}"
        );
        assert!(message.contains("typo"), "{message}");
    }
}
