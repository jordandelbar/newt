use std::collections::HashMap;

use bytes::Bytes;

use crate::{
    engine::InferError,
    model::{Model, TensorInfo},
    tensor::{DataType, Shape, Tensor},
};

pub(crate) trait RequestInput {
    fn name(&self) -> &str;
    fn datatype(&self) -> &str;
    fn shape(&self) -> &[i64];
}

impl<I: RequestInput, P> RequestInput for (I, P) {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn datatype(&self) -> &str {
        self.0.datatype()
    }
    fn shape(&self) -> &[i64] {
        self.0.shape()
    }
}

impl Model {
    pub(crate) fn validate_inputs<T: RequestInput>(
        &self,
        items: Vec<T>,
        mut to_tensor: impl FnMut(&TensorInfo, T, Shape) -> Result<Tensor, InferError>,
    ) -> Result<(Vec<Tensor>, usize), InferError> {
        let info = self.ready_info()?;
        let declared = &info.inputs;
        let ordered = order_input(&self.name, declared, items, |item| item.name())?;
        let batch_size = if info.batched {
            check_batch(
                &self.name,
                ordered.iter().map(|item| (item.name(), item.shape())),
                info.max_batch,
            )?
        } else {
            1
        };
        let mut tensors = Vec::with_capacity(ordered.len());
        for (expected, item) in declared.iter().zip(ordered) {
            let shape = check_input(
                &self.name,
                expected,
                item.datatype(),
                item.shape(),
                info.batched,
            )?;
            tensors.push(to_tensor(expected, item, shape)?);
        }
        Ok((tensors, batch_size))
    }
}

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

fn order_input<T>(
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

fn check_batch<'a>(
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

fn check_input(
    model: &str,
    expected: &TensorInfo,
    datatype: &str,
    request: &[i64],
    batched: bool,
) -> Result<Shape, InferError> {
    let name = &expected.name;
    if DataType::parse(datatype) != Some(expected.datatype) {
        return Err(bad(format!(
            "inference input '{name}' data-type is '{datatype}', but model '{model}' expects '{}'",
            expected.datatype.as_str()
        )));
    }
    if request.iter().any(|&dim| dim < 0) {
        return Err(bad(format!(
            "input '{name}' for model '{model}' has a negative dimension in shape {}",
            dims(request)
        )));
    }
    let shape = Shape::new(request.iter().map(|&dim| dim as usize).collect());
    if shape
        .dims()
        .iter()
        .try_fold(expected.datatype.size(), |bytes, &dim| {
            bytes.checked_mul(dim)
        })
        .is_none()
    {
        return Err(bad(format!(
            "input '{name}' for model '{model}' has shape {}, which is too large",
            dims(request)
        )));
    }
    let batch_dims = usize::from(batched);
    let item = shape.dims().get(batch_dims..).unwrap_or_default();
    if !expected.admits(item) {
        if let Some(out) = expected.out_of_profile(item) {
            return Err(bad(format!(
                "input '{name}' for model '{model}' has dimension {} = {}, outside the engine profile [{}, {}]",
                out.dim + batch_dims,
                out.size,
                out.min,
                out.max
            )));
        }
        return Err(bad(format!(
            "unexpected shape for input '{name}' for model '{model}'. Expected {}, got {}. NOTE: ...",
            dims(&expected.declared(batched)),
            dims(request)
        )));
    }
    Ok(shape)
}

pub(crate) fn check_raw_input(
    model: &str,
    expected: &TensorInfo,
    raw: Bytes,
    shape: Shape,
) -> Result<Tensor, InferError> {
    let input_bytes = shape.element_count() * expected.datatype.size();
    if raw.len() != input_bytes {
        return Err(bad(format!(
            "input byte size mismatch for input '{}' for model '{model}'. Expected {input_bytes}, got {}",
            expected.name,
            raw.len()
        )));
    }
    Ok(Tensor::from_bytes(raw, shape, expected.datatype))
}

pub(crate) fn check_json_input(
    expected: &TensorInfo,
    data: Bytes,
    len: usize,
    shape: Shape,
) -> Result<Tensor, InferError> {
    if len != shape.element_count() {
        return Err(bad(
            "Unable to parse 'data': Shape does not match true shape of 'data' field".to_string(),
        ));
    }
    Ok(Tensor::from_bytes(data, shape, expected.datatype))
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use rstest::rstest;

    use super::{check_batch, check_input, check_json_input, check_raw_input, dims, order_input};
    use crate::{
        engine::InferError,
        model::TensorInfo,
        tensor::{DataType, Dim, Shape},
    };

    fn declared(names: &[&str]) -> Vec<TensorInfo> {
        names
            .iter()
            .map(|&name| TensorInfo::new(name.to_string(), DataType::Fp32, &[-1, 4]).unwrap())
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

    fn spec(pattern: &[i64]) -> TensorInfo {
        TensorInfo {
            name: "x".to_string(),
            datatype: DataType::Fp32,
            item: pattern[1..]
                .iter()
                .map(|&dim| match dim {
                    -1 => Dim::Any,
                    size => Dim::Fixed(size as usize),
                })
                .collect(),
        }
    }

    #[rstest]
    #[case::fixed(&[-1, 4], &[2, 4], vec![2, 4])]
    #[case::dynamic(&[-1, 3, -1, -1], &[1, 3, 224, 288], vec![1, 3, 224, 288])]
    #[case::zero_in_a_dynamic_dim(&[-1, 3, -1, 5], &[1, 3, 0, 5], vec![1, 3, 0, 5])]
    fn returns_the_request_shape_that_fits_the_pattern(
        #[case] pattern: &[i64],
        #[case] shape: &[i64],
        #[case] expected: Vec<usize>,
    ) {
        assert_eq!(
            check_input("m", &spec(pattern), "FP32", shape, true).unwrap(),
            Shape::new(expected)
        );
    }

    #[rstest]
    #[case::wrong_fixed_dim(&[-1, 3, -1, -1], &[1, 4, 5, 5])]
    #[case::zero_in_a_fixed_dim(&[-1, 4], &[1, 0])]
    #[case::too_few_dims(&[-1, 3, -1, -1], &[1, 3, 5])]
    #[case::too_many_dims(&[-1, 4], &[1, 4, 1])]
    fn rejects_a_shape_outside_the_pattern(#[case] pattern: &[i64], #[case] shape: &[i64]) {
        let message = bad_request(check_input("m", &spec(pattern), "FP32", shape, true));
        let triton = format!(
            "unexpected shape for input 'x' for model 'm'. Expected {}, got {}. NOTE:",
            dims(pattern),
            dims(shape)
        );
        assert!(message.starts_with(&triton), "{message}");
    }

    fn profile(min: usize, max: usize) -> TensorInfo {
        TensorInfo {
            name: "x".to_string(),
            datatype: DataType::Fp32,
            item: vec![Dim::Fixed(3), Dim::Bounded { min, max }],
        }
    }

    #[test]
    fn a_dim_inside_the_profile_is_accepted() {
        assert_eq!(
            check_input("m", &profile(16, 256), "FP32", &[2, 3, 256], true).unwrap(),
            Shape::new(vec![2, 3, 256])
        );
    }

    #[rstest]
    #[case::above(&[1, 3, 300], 300)]
    #[case::below(&[1, 3, 8], 8)]
    #[case::zero(&[1, 3, 0], 0)]
    fn a_dim_outside_the_profile_names_the_dim_and_the_bounds(
        #[case] shape: &[i64],
        #[case] size: usize,
    ) {
        assert_eq!(
            bad_request(check_input("m", &profile(16, 256), "FP32", shape, true)),
            format!(
                "input 'x' for model 'm' has dimension 2 = {size}, outside the engine profile [16, 256]"
            )
        );
    }

    #[rstest]
    #[case::too_many_dims(&[1, 3, 20, 1])]
    #[case::wrong_fixed_dim(&[1, 4, 20])]
    #[case::wrong_fixed_dim_and_outside_the_profile(&[1, 4, 300])]
    fn a_rank_or_fixed_dim_error_keeps_tritons_message_on_a_bounded_input(#[case] shape: &[i64]) {
        let message = bad_request(check_input("m", &profile(16, 256), "FP32", shape, true));
        let triton = format!(
            "unexpected shape for input 'x' for model 'm'. Expected [-1,3,-1], got {}. NOTE:",
            dims(shape)
        );
        assert!(message.starts_with(&triton), "{message}");
    }

    #[rstest]
    #[case::minus_one_in_a_dynamic_dim(&[-1, 3, -1, 5], &[1, 3, -1, 5])]
    #[case::minus_two_in_a_dynamic_dim(&[-1, 3, -1, 5], &[1, 3, -2, 5])]
    #[case::negative_in_a_fixed_dim(&[-1, 4], &[1, -4])]
    fn rejects_a_negative_dimension(#[case] pattern: &[i64], #[case] shape: &[i64]) {
        assert_eq!(
            bad_request(check_input("m", &spec(pattern), "FP32", shape, true)),
            format!(
                "input 'x' for model 'm' has a negative dimension in shape {}",
                dims(shape)
            )
        );
    }

    #[rstest]
    #[case::element_count_wraps(&[1, 3, 1 << 62, 4])]
    #[case::byte_size_wraps(&[1, 3, 1 << 62, 1])]
    fn rejects_a_shape_whose_size_overflows(#[case] shape: &[i64]) {
        assert_eq!(
            bad_request(check_input(
                "m",
                &spec(&[-1, 3, -1, -1]),
                "FP32",
                shape,
                true
            )),
            format!(
                "input 'x' for model 'm' has shape {}, which is too large",
                dims(shape)
            )
        );
    }

    #[rstest]
    #[case::fixed(&[-1, 4], vec![2, 4])]
    #[case::dynamic(&[-1, 3, -1], vec![2, 3, 5])]
    #[case::zero_in_a_dynamic_dim(&[-1, 3, -1], vec![1, 3, 0])]
    fn raw_input_takes_the_size_of_the_request_shape(
        #[case] pattern: &[i64],
        #[case] dims: Vec<usize>,
    ) {
        let shape = Shape::new(dims);
        let raw = Bytes::from(vec![0u8; shape.element_count() * 4]);

        let tensor = check_raw_input("m", &spec(pattern), raw, shape.clone()).unwrap();

        assert_eq!(tensor.shape(), &shape);
    }

    #[test]
    fn raw_input_of_another_size_is_refused() {
        let raw = Bytes::from(vec![0u8; 116]);

        assert_eq!(
            bad_request(check_raw_input(
                "m",
                &spec(&[-1, 3, -1]),
                raw,
                Shape::new(vec![2, 3, 5])
            )),
            "input byte size mismatch for input 'x' for model 'm'. Expected 120, got 116"
        );
    }

    #[rstest]
    #[case::dynamic(vec![2, 3, 5], 30)]
    #[case::zero_in_a_dynamic_dim(vec![1, 3, 0], 0)]
    fn json_input_takes_the_value_count_of_the_request_shape(
        #[case] dims: Vec<usize>,
        #[case] values: usize,
    ) {
        let shape = Shape::new(dims);
        let data = Bytes::from(vec![0u8; values * 4]);

        let tensor = check_json_input(&spec(&[-1, 3, -1]), data, values, shape.clone()).unwrap();

        assert_eq!(tensor.shape(), &shape);
    }

    #[test]
    fn json_input_with_another_value_count_is_refused() {
        let data = Bytes::from(vec![0u8; 29 * 4]);

        assert_eq!(
            bad_request(check_json_input(
                &spec(&[-1, 3, -1]),
                data,
                29,
                Shape::new(vec![2, 3, 5])
            )),
            "Unable to parse 'data': Shape does not match true shape of 'data' field"
        );
    }
}
