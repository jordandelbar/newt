use bytes::Bytes;

use crate::{
    engine::{Error, InferenceOutput},
    model::ModelInfo,
    tensor::{DataType, Shape, Tensor},
};

#[cfg(any(feature = "ort", feature = "tract"))]
mod onnx;

#[cfg(feature = "ort")]
mod onnxruntime;

#[cfg(feature = "tract")]
#[cfg_attr(feature = "ort", allow(dead_code))]
mod tract;

#[cfg(feature = "tensorrt")]
mod tensorrt;

#[cfg(feature = "ort")]
pub use onnxruntime::OrtInstance;
#[cfg(feature = "tensorrt")]
pub use tensorrt::TensorrtInstance;
#[cfg(all(feature = "tract", not(feature = "ort")))]
pub use tract::TractInstance;

#[cfg(any(feature = "ort", feature = "tract"))]
pub fn pack_inputs<T: crate::tensor::Element>(
    inputs: Vec<Tensor>,
    buffer: &mut Vec<T>,
) -> Result<Shape, Error> {
    let dims = stacked_dims(&inputs)?;
    buffer.clear();
    for input in inputs {
        T::read(input.as_bytes(), buffer);
    }
    Ok(Shape::new(dims))
}

pub fn stacked_dims(tensors: &[Tensor]) -> Result<Vec<usize>, Error> {
    let (&first, item) = tensors
        .first()
        .ok_or("inputs is empty")?
        .shape()
        .dims()
        .split_first()
        .ok_or("an input has no dimensions")?;
    let mut stacked = first;
    for tensor in &tensors[1..] {
        match tensor.shape().dims().split_first() {
            Some((&size, rest)) if rest == item => stacked += size,
            _ => return Err("inputs have different item shapes".to_string()),
        }
    }
    Ok(std::iter::once(stacked)
        .chain(item.iter().copied())
        .collect())
}

pub fn split_outputs(
    datatype: DataType,
    batched_outputs: Bytes,
    output: &Shape,
    batch_sizes: &[usize],
    batched: bool,
) -> Result<Vec<Tensor>, Error> {
    if !batched {
        if batch_sizes.len() != 1 {
            return Err("a model without batching runs one request at a time".to_string());
        }
        if batched_outputs.len() != output.element_count() * datatype.size() {
            return Err("buffer length is incorrect".to_string());
        }
        return Ok(vec![Tensor::from_bytes(
            batched_outputs,
            output.clone(),
            datatype,
        )]);
    }
    if batch_sizes.is_empty() {
        return Err("batch size is zero".to_string());
    }
    let (&rows, item) = output
        .dims()
        .split_first()
        .ok_or("output has no batch dimension")?;
    if rows != batch_sizes.iter().sum::<usize>() {
        return Err("output batch is incorrect".to_string());
    }
    let item_bytes = datatype.size() * item.iter().product::<usize>();
    if batched_outputs.len() != batch_sizes.iter().sum::<usize>() * item_bytes {
        return Err("buffer length is incorrect".to_string());
    }
    let mut outputs = Vec::with_capacity(batch_sizes.len());
    let mut offset = 0;
    for &batch_size in batch_sizes {
        let length = batch_size * item_bytes;
        let mut dims = vec![batch_size];
        dims.extend_from_slice(item);
        outputs.push(Tensor::from_bytes(
            batched_outputs.slice(offset..offset + length),
            Shape::new(dims),
            datatype,
        ));
        offset += length;
    }
    Ok(outputs)
}

#[cfg(any(feature = "ort", feature = "tract", test))]
pub trait RunBatch {
    fn run(
        &mut self,
        inputs: Vec<Vec<Tensor>>,
        rows: &[usize],
    ) -> Result<Vec<InferenceOutput>, Error>;

    fn max_batch(&self) -> Option<usize> {
        None
    }
}

#[cfg(any(feature = "ort", feature = "tract", test))]
impl<F> RunBatch for F
where
    F: FnMut(Vec<Vec<Tensor>>, &[usize]) -> Result<Vec<InferenceOutput>, Error>,
{
    fn run(
        &mut self,
        inputs: Vec<Vec<Tensor>>,
        rows: &[usize],
    ) -> Result<Vec<InferenceOutput>, Error> {
        self(inputs, rows)
    }
}

pub trait ModelInstance {
    /// `inputs[i]` holds input i of every job in the batch, in job order, and
    /// `rows[j]` the rows of job j.
    fn submit(&mut self, inputs: Vec<Vec<Tensor>>, rows: Vec<usize>) -> Result<(), Error>;

    fn ready(&self) -> bool;

    fn collect(&mut self) -> Result<Vec<InferenceOutput>, Error>;

    fn depth(&self) -> usize {
        1
    }

    fn max_batch(&self) -> Option<usize> {
        None
    }
}

#[cfg(any(feature = "ort", feature = "tract", test))]
pub struct Immediate<R> {
    runner: R,
    results: std::collections::VecDeque<Result<Vec<InferenceOutput>, Error>>,
}

#[cfg(any(feature = "ort", feature = "tract", test))]
impl<R> Immediate<R> {
    pub fn new(runner: R) -> Self {
        Self {
            runner,
            results: Default::default(),
        }
    }
}

#[cfg(any(feature = "ort", feature = "tract", test))]
impl<R: RunBatch> ModelInstance for Immediate<R> {
    fn submit(&mut self, inputs: Vec<Vec<Tensor>>, rows: Vec<usize>) -> Result<(), Error> {
        let result = self.runner.run(inputs, &rows);
        self.results.push_back(result);
        Ok(())
    }

    fn ready(&self) -> bool {
        true
    }

    fn collect(&mut self) -> Result<Vec<InferenceOutput>, Error> {
        self.results
            .pop_front()
            .unwrap_or_else(|| Err("no batch was submitted".to_string()))
    }

    fn max_batch(&self) -> Option<usize> {
        self.runner.max_batch()
    }
}

impl ModelInstance for Box<dyn ModelInstance> {
    fn submit(&mut self, inputs: Vec<Vec<Tensor>>, rows: Vec<usize>) -> Result<(), Error> {
        (**self).submit(inputs, rows)
    }

    fn ready(&self) -> bool {
        (**self).ready()
    }

    fn collect(&mut self) -> Result<Vec<InferenceOutput>, Error> {
        (**self).collect()
    }

    fn depth(&self) -> usize {
        (**self).depth()
    }

    fn max_batch(&self) -> Option<usize> {
        (**self).max_batch()
    }
}

pub(crate) fn model_file<'a>(
    config: &'a crate::grpc::proto::ModelConfig,
    cc: Option<&str>,
    default: &'a str,
) -> &'a str {
    cc.and_then(|cc| config.cc_model_filenames.get(cc))
        .or(Some(&config.default_model_filename).filter(|name| !name.is_empty()))
        .map_or(default, String::as_str)
}

pub fn load_instance(
    entry: &crate::repository::ModelEntry,
) -> Result<(Box<dyn ModelInstance>, ModelInfo), Error> {
    let (instance, info): (Box<dyn ModelInstance>, ModelInfo) = match entry.config.platform.as_str()
    {
        #[cfg(feature = "tensorrt")]
        "tensorrt_plan" => {
            let cc = tensorrt::compute_capability()?;
            let file = model_file(&entry.config, Some(cc.as_str()), "model.plan");
            let instance = TensorrtInstance::load(
                &entry.version_dir.join(file).to_string_lossy(),
                &entry.config,
            )
            // Engines are built per GPU, so name both the file and this GPU.
            .map_err(|e| format!("{file} for compute capability {cc}: {e}"))?;
            let info = instance.info().clone();
            (Box::new(instance), info)
        }
        #[cfg(feature = "ort")]
        "onnxruntime_onnx" => {
            let path = entry
                .version_dir
                .join(model_file(&entry.config, None, "model.onnx"));
            let path = path.to_string_lossy();
            let info = onnx::read_model_info(&path, &entry.config)?;
            let instance = OrtInstance::load(&path, info.clone()).map_err(|e| e.to_string())?;
            (Box::new(Immediate::new(instance)), info)
        }
        #[cfg(all(feature = "tract", not(feature = "ort")))]
        "onnxruntime_onnx" => {
            let path = entry
                .version_dir
                .join(model_file(&entry.config, None, "model.onnx"));
            let path = path.to_string_lossy();
            let info = onnx::read_model_info(&path, &entry.config)?;
            let instance = TractInstance::load(&path, info.clone()).map_err(|e| e.to_string())?;
            (Box::new(Immediate::new(instance)), info)
        }
        other => return Err(format!("platform {other:?} is not supported by this build")),
    };

    if let Some(max) = instance.max_batch().filter(|_| info.batched) {
        let wanted = info.max_batch;
        if wanted > max {
            return Err(format!(
                "max_batch_size {wanted} in config.pbtxt exceeds the engine's maximum batch {max}"
            ));
        }
    }
    let info = info.narrowed_by(&entry.config)?;
    Ok((instance, info))
}

#[cfg(test)]
mod tests {

    mod model_file {
        use rstest::rstest;

        use crate::{backend::model_file, grpc::proto::ModelConfig};

        #[rstest]
        #[case::cc_match_wins(Some("7.5"), "b.plan", "a.plan")]
        #[case::no_cc_skips_cc_files(None, "b.plan", "b.plan")]
        #[case::unknown_cc_falls_to_default_name(Some("8.9"), "b.plan", "b.plan")]
        #[case::nothing_set_is_the_platform_default(Some("8.9"), "", "model.plan")]
        fn picks_like_triton(
            #[case] cc: Option<&str>,
            #[case] default_name: &str,
            #[case] want: &str,
        ) {
            let config = ModelConfig {
                cc_model_filenames: [("7.5".to_string(), "a.plan".to_string())].into(),
                default_model_filename: default_name.to_string(),
                ..Default::default()
            };

            assert_eq!(model_file(&config, cc, "model.plan"), want);
        }
    }

    mod split_outputs {

        use rstest::rstest;

        use crate::{
            backend::split_outputs,
            tensor::{DataType, Element, Shape, Tensor},
        };

        fn split(
            scores: &[f32],
            output: Vec<usize>,
            batch_sizes: &[usize],
        ) -> Result<Vec<Tensor>, String> {
            split_outputs(
                DataType::Fp32,
                f32::write(scores),
                &Shape::new(output),
                batch_sizes,
                true,
            )
        }

        #[test]
        fn single_image_keeps_its_thousand_scores() {
            let scores: Vec<f32> = (0..1000).map(|value| value as f32).collect();
            let outputs = split(&scores, vec![1, 1000], &[1]).unwrap();
            assert_eq!(outputs, vec![Tensor::from_f32(&scores, vec![1, 1000])]);
        }

        #[test]
        fn multiple_images_keep_row_order_and_all_scores() {
            let scores: Vec<f32> = (0..3000).map(|value| value as f32).collect();
            let outputs = split(&scores, vec![3, 1000], &[1, 1, 1]).unwrap();
            assert_eq!(outputs.len(), 3);
            for (row, tensor) in outputs.iter().enumerate() {
                assert_eq!(tensor.shape().dims()[0], 1);
                let scores: Vec<f32> = tensor.f32s().collect();
                assert_eq!(scores.len(), 1000);
                for (column, &score) in scores.iter().enumerate() {
                    assert_eq!(score, (row * 1000 + column) as f32);
                }
            }
        }

        #[test]
        fn each_input_gets_all_of_its_rows_in_one_piece() {
            let scores: Vec<f32> = (0..30).map(|value| value as f32).collect();

            let outputs = split(&scores, vec![3, 10], &[2, 1]).unwrap();

            assert_eq!(
                outputs,
                vec![
                    Tensor::from_f32(&scores[..20], vec![2, 10]),
                    Tensor::from_f32(&scores[20..], vec![1, 10]),
                ]
            );
        }

        #[test]
        fn slices_take_the_item_dims_the_backend_reports() {
            let scores: Vec<f32> = (0..36).map(|value| value as f32).collect();

            let outputs = split(&scores, vec![3, 2, 6], &[2, 1]).unwrap();

            assert_eq!(
                outputs,
                vec![
                    Tensor::from_f32(&scores[..24], vec![2, 2, 6]),
                    Tensor::from_f32(&scores[24..], vec![1, 2, 6]),
                ]
            );
        }

        #[test]
        fn an_empty_output_gives_empty_slices() {
            let outputs = split(&[], vec![3, 0], &[2, 1]).unwrap();

            assert_eq!(
                outputs,
                vec![
                    Tensor::from_f32(&[], vec![2, 0]),
                    Tensor::from_f32(&[], vec![1, 0]),
                ]
            );
        }

        #[rstest]
        #[case::no_inputs(vec![], vec![0, 1000], vec![], "batch size is zero")]
        #[case::missing_scores(vec![0.0; 1999], vec![2, 1000], vec![1, 1], "buffer length is incorrect")]
        #[case::extra_scores(vec![0.0; 2001], vec![2, 1000], vec![1, 1], "buffer length is incorrect")]
        #[case::output_batch_differs(vec![0.0; 3000], vec![3, 1000], vec![1, 1], "output batch is incorrect")]
        fn rejects_outputs_that_do_not_fill_the_batch(
            #[case] scores: Vec<f32>,
            #[case] output: Vec<usize>,
            #[case] batch_sizes: Vec<usize>,
            #[case] expected_error: &str,
        ) {
            assert_eq!(
                split(&scores, output, &batch_sizes).unwrap_err(),
                expected_error
            );
        }
    }

    #[cfg(any(feature = "ort", feature = "tract"))]
    mod pack_inputs {

        use rstest::rstest;

        use crate::{
            backend::pack_inputs,
            tensor::{Shape, Tensor},
        };

        const IMAGE_SIZE: usize = 3 * 224 * 224;

        fn rows(value: f32, dims: Vec<usize>) -> Tensor {
            let len = dims.iter().product();
            Tensor::from_f32(&vec![value; len], dims)
        }

        #[test]
        fn single_image_has_batch_dimension_and_preserves_values() {
            let input: Vec<f32> = (0..IMAGE_SIZE).map(|n| n as f32).collect();
            let mut packed: Vec<f32> = Vec::new();

            let shape = pack_inputs(
                vec![Tensor::from_f32(&input, vec![1, 3, 224, 224])],
                &mut packed,
            )
            .unwrap();

            assert_eq!(shape, Shape::new(vec![1, 3, 224, 224]));
            assert_eq!(packed, input);
        }

        #[test]
        fn multiple_images_are_concatenated_in_request_order() {
            let mut packed: Vec<f32> = Vec::new();
            let shape = pack_inputs(
                vec![
                    rows(1.0, vec![1, 3, 224, 224]),
                    rows(2.0, vec![1, 3, 224, 224]),
                    rows(3.0, vec![1, 3, 224, 224]),
                ],
                &mut packed,
            )
            .unwrap();
            assert_eq!(shape, Shape::new(vec![3, 3, 224, 224]));
            assert_eq!(packed.len(), 3 * IMAGE_SIZE);
            for (index, image) in packed.as_chunks::<IMAGE_SIZE>().0.iter().enumerate() {
                assert!(image.iter().all(|&value| value == (index + 1) as f32));
            }
        }

        #[test]
        fn the_batch_adds_up_the_rows_of_every_input() {
            let mut packed: Vec<f32> = Vec::new();

            let shape = pack_inputs(
                vec![rows(1.0, vec![2, 784]), rows(2.0, vec![1, 784])],
                &mut packed,
            )
            .unwrap();

            assert_eq!(shape, Shape::new(vec![3, 784]));
            assert_eq!(packed.len(), 3 * 784);
        }

        #[test]
        fn inputs_with_an_empty_item_dim_pack_to_nothing() {
            let mut packed: Vec<f32> = Vec::new();

            let shape = pack_inputs(
                vec![rows(0.0, vec![1, 3, 0]), rows(0.0, vec![2, 3, 0])],
                &mut packed,
            )
            .unwrap();

            assert_eq!(shape, Shape::new(vec![3, 3, 0]));
            assert!(packed.is_empty());
        }

        #[rstest]
        #[case::empty_batch(vec![], "inputs is empty")]
        #[case::other_item_dims(
            vec![rows(0.0, vec![1, 784]), rows(0.0, vec![1, 10])],
            "inputs have different item shapes"
        )]
        #[case::same_size_other_dims(
            vec![rows(0.0, vec![1, 2, 5]), rows(0.0, vec![1, 5, 2])],
            "inputs have different item shapes"
        )]
        fn rejects_inputs_that_cannot_share_a_batch(
            #[case] inputs: Vec<Tensor>,
            #[case] expected_error: &str,
        ) {
            let packed = pack_inputs(inputs, &mut Vec::<f32>::new());

            assert_eq!(packed.unwrap_err(), expected_error);
        }

        #[test]
        fn a_second_batch_replaces_the_first_and_reuses_the_allocation() {
            let mut buffer: Vec<f32> = Vec::new();
            pack_inputs(
                vec![rows(1.0, vec![1, 784]), rows(2.0, vec![1, 784])],
                &mut buffer,
            )
            .unwrap();
            let allocation = buffer.as_ptr();

            let shape = pack_inputs(vec![rows(3.0, vec![1, 784])], &mut buffer).unwrap();

            assert_eq!(shape, Shape::new(vec![1, 784]));
            assert_eq!(buffer, vec![3.0; 784], "old rows must not survive");
            assert_eq!(
                buffer.as_ptr(),
                allocation,
                "a smaller batch must not reallocate"
            );
        }
    }
}
