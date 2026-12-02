use crate::engine::{Error, InferenceOutput};
use crate::model::{ModelInfo, TensorInfo};
use crate::tensor::{Element, Tensor};
use bytes::Bytes;

#[cfg(feature = "ort")]
mod onnxruntime;

#[cfg(feature = "tract")]
#[cfg_attr(feature = "ort", allow(dead_code))]
mod tract;

#[cfg(feature = "tensorrt")]
mod tensorrt;

#[cfg(feature = "ort")]
pub use onnxruntime::OrtInstance;

#[cfg(all(feature = "tract", not(feature = "ort")))]
pub use tract::TractInstance;

#[cfg(feature = "tensorrt")]
pub use tensorrt::TensorrtInstance;

#[cfg(any(feature = "ort", feature = "tract"))]
pub fn pack_inputs<T: Element>(
    expected: &TensorInfo,
    inputs: Vec<Tensor>,
    buffer: &mut Vec<T>,
) -> Result<Vec<usize>, Error> {
    if inputs.is_empty() {
        return Err("inputs is empty".to_string());
    }
    let batch_size: usize = inputs.iter().map(|tensor| tensor.batch_size()).sum();
    buffer.clear();
    for input in inputs {
        if input.as_bytes().len()
            != input.batch_size() * expected.datatype.size() * expected.item_len()
        {
            return Err("input size is incorrect".to_string());
        }
        T::read(input.as_bytes(), buffer);
    }
    let mut shape = vec![batch_size];
    shape.extend(expected.shape[1..].iter().map(|&dim| dim as usize));
    Ok(shape)
}

pub fn split_outputs(
    expected: &TensorInfo,
    batched_outputs: Bytes,
    batch_sizes: &[usize],
) -> Result<Vec<Tensor>, Error> {
    if batch_sizes.is_empty() {
        return Err("batch size is zero".to_string());
    }
    let item_bytes = expected.datatype.size() * expected.item_len();
    if batched_outputs.len() != batch_sizes.iter().sum::<usize>() * item_bytes {
        return Err("buffer length is incorrect".to_string());
    }
    let mut outputs = Vec::with_capacity(batch_sizes.len());
    let mut offset = 0;
    for &batch_size in batch_sizes {
        let length = batch_size * item_bytes;
        let mut shape = vec![batch_size];
        shape.extend(expected.shape[1..].iter().map(|&dim| dim as usize));
        outputs.push(Tensor::from_bytes(
            batched_outputs.slice(offset..offset + length),
            shape,
            expected.datatype,
        ));
        offset += length;
    }
    Ok(outputs)
}

#[cfg(any(feature = "ort", feature = "tract", test))]
pub trait RunBatch {
    fn run(&mut self, inputs: Vec<Vec<Tensor>>) -> Result<Vec<InferenceOutput>, Error>;

    fn max_batch(&self) -> Option<usize> {
        None
    }
}

#[cfg(any(feature = "ort", feature = "tract", test))]
impl<F> RunBatch for F
where
    F: FnMut(Vec<Vec<Tensor>>) -> Result<Vec<InferenceOutput>, Error>,
{
    fn run(&mut self, inputs: Vec<Vec<Tensor>>) -> Result<Vec<InferenceOutput>, Error> {
        self(inputs)
    }
}

pub trait ModelInstance {
    /// `inputs[i]` holds input i of every job in the batch, in job order.
    fn submit(&mut self, inputs: Vec<Vec<Tensor>>) -> Result<(), Error>;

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
    fn submit(&mut self, inputs: Vec<Vec<Tensor>>) -> Result<(), Error> {
        let result = self.runner.run(inputs);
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
    fn submit(&mut self, inputs: Vec<Vec<Tensor>>) -> Result<(), Error> {
        (**self).submit(inputs)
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

pub fn load_instance(
    entry: &crate::repository::ModelEntry,
) -> Result<(Box<dyn ModelInstance>, ModelInfo), Error> {
    let (instance, info): (Box<dyn ModelInstance>, ModelInfo) = match entry.config.platform.as_str()
    {
        #[cfg(feature = "tensorrt")]
        "tensorrt_plan" => {
            let cc = tensorrt::compute_capability()?;
            let file = entry.config.cc_model_filenames.get(&cc).ok_or_else(|| {
                format!("no engine for compute capability {cc} in cc_model_filenames")
            })?;
            let instance = TensorrtInstance::load(&entry.version_dir.join(file).to_string_lossy())?;
            let info = instance.info().clone();
            (Box::new(instance), info)
        }
        #[cfg(feature = "ort")]
        "onnxruntime_onnx" => {
            let path = entry.version_dir.join("model.onnx");
            let path = path.to_string_lossy();
            let info = crate::onnx::read_model_info(&path)?;
            let instance = OrtInstance::load(&path, info.clone()).map_err(|e| e.to_string())?;
            (Box::new(Immediate::new(instance)), info)
        }
        #[cfg(all(feature = "tract", not(feature = "ort")))]
        "onnxruntime_onnx" => {
            let path = entry.version_dir.join("model.onnx");
            let path = path.to_string_lossy();
            let info = crate::onnx::read_model_info(&path)?;
            let instance = TractInstance::load(&path, info.clone()).map_err(|e| e.to_string())?;
            (Box::new(Immediate::new(instance)), info)
        }
        other => return Err(format!("platform {other:?} is not supported by this build")),
    };

    if let Some(max) = instance.max_batch() {
        let wanted = entry.config.max_batch_size as usize;
        if wanted > max {
            return Err(format!(
                "max_batch_size {wanted} in config.pbtxt exceeds the engine's maximum batch {max}"
            ));
        }
    }
    Ok((instance, info))
}

#[cfg(test)]
mod tests {

    mod split_outputs {

        use crate::backend::split_outputs;
        use crate::model::{ModelInfo, TensorInfo};
        use crate::tensor::{Element, Tensor};
        use rstest::rstest;

        #[test]
        fn single_image_keeps_its_thousand_scores() {
            let scores: Vec<f32> = (0..1000).map(|value| value as f32).collect();
            let outputs = split_outputs(
                &crate::model::ModelInfo::resnet().outputs.remove(0),
                f32::write(&scores),
                &[1],
            )
            .unwrap();
            assert_eq!(outputs, vec![Tensor::from_f32(&scores, vec![1, 1000])]);
        }

        #[test]
        fn multiple_images_keep_row_order_and_all_scores() {
            let scores: Vec<f32> = (0..3000).map(|value| value as f32).collect();
            let outputs = split_outputs(
                &crate::model::ModelInfo::resnet().outputs.remove(0),
                f32::write(&scores),
                &[1, 1, 1],
            )
            .unwrap();
            assert_eq!(outputs.len(), 3);
            for (row, tensor) in outputs.iter().enumerate() {
                assert_eq!(tensor.batch_size(), 1);
                let scores: Vec<f32> = tensor.f32s().collect();
                assert_eq!(scores.len(), 1000);
                for (column, &score) in scores.iter().enumerate() {
                    assert_eq!(score, (row * 1000 + column) as f32);
                }
            }
        }

        #[test]
        fn follows_another_model_signature() {
            let probs = crate::model::ModelInfo::mnist().outputs.remove(0);
            let scores: Vec<f32> = (0..20).map(|value| value as f32).collect();

            let outputs = split_outputs(&probs, f32::write(&scores), &[1, 1]).unwrap();

            assert_eq!(
                outputs,
                vec![
                    Tensor::from_f32(&scores[..10], vec![1, 10]),
                    Tensor::from_f32(&scores[10..], vec![1, 10]),
                ]
            );
        }

        #[test]
        fn each_input_gets_all_of_its_rows_in_one_piece() {
            let probs = crate::model::ModelInfo::mnist().outputs.remove(0);
            let scores: Vec<f32> = (0..30).map(|value| value as f32).collect();

            let outputs = split_outputs(&probs, f32::write(&scores), &[2, 1]).unwrap();

            assert_eq!(
                outputs,
                vec![
                    Tensor::from_f32(&scores[..20], vec![2, 10]),
                    Tensor::from_f32(&scores[20..], vec![1, 10]),
                ]
            );
        }

        #[rstest]
        #[case::no_inputs(ModelInfo::resnet().outputs.remove(0), vec![], vec![], "batch size is zero")]
        #[case::missing_scores(
            ModelInfo::resnet().outputs.remove(0),
            vec![0.0; 1999],
            vec![1, 1],
            "buffer length is incorrect"
        )]
        #[case::extra_scores(
            ModelInfo::resnet().outputs.remove(0),
            vec![0.0; 2001],
            vec![1, 1],
            "buffer length is incorrect"
        )]
        #[case::scores_sized_for_another_model(
            ModelInfo::mnist().outputs.remove(0),
            vec![0.0; 2000],
            vec![1, 1],
            "buffer length is incorrect"
        )]
        fn rejects_scores_that_do_not_fill_the_batch(
            #[case] output: TensorInfo,
            #[case] scores: Vec<f32>,
            #[case] batch_sizes: Vec<usize>,
            #[case] expected_error: &str,
        ) {
            let outputs = split_outputs(&output, f32::write(&scores), &batch_sizes);

            assert_eq!(outputs.unwrap_err(), expected_error);
        }
    }

    #[cfg(any(feature = "ort", feature = "tract"))]
    mod pack_inputs {

        use crate::backend::pack_inputs;
        use crate::model::{ModelInfo, TensorInfo};
        use crate::tensor::tensors;
        use rstest::rstest;

        const IMAGE_SIZE: usize = 3 * 224 * 224;

        #[test]
        fn single_image_has_batch_dimension_and_preserves_values() {
            let input: Vec<f32> = (0..IMAGE_SIZE).map(|n| n as f32).collect();
            let expected = input.clone();
            let mut packed: Vec<f32> = Vec::new();
            let shape = pack_inputs(
                &crate::model::ModelInfo::resnet().inputs.remove(0),
                tensors(&[input]),
                &mut packed,
            )
            .unwrap();
            assert_eq!(shape, [1, 3, 224, 224]);
            assert_eq!(packed, expected);
        }

        #[test]
        fn multiple_images_are_concatenated_in_request_order() {
            let mut packed: Vec<f32> = Vec::new();
            let shape = pack_inputs(
                &crate::model::ModelInfo::resnet().inputs.remove(0),
                tensors(&[
                    vec![1.0; IMAGE_SIZE],
                    vec![2.0; IMAGE_SIZE],
                    vec![3.0; IMAGE_SIZE],
                ]),
                &mut packed,
            )
            .unwrap();
            assert_eq!(shape, [3, 3, 224, 224]);
            assert_eq!(packed.len(), 3 * IMAGE_SIZE);
            for (index, image) in packed.as_chunks::<IMAGE_SIZE>().0.iter().enumerate() {
                assert!(image.iter().all(|&value| value == (index + 1) as f32));
            }
        }

        #[test]
        fn follows_another_model_signature() {
            let pixels = crate::model::ModelInfo::mnist().inputs.remove(0);

            let mut packed: Vec<f32> = Vec::new();
            let shape = pack_inputs(
                &pixels,
                tensors(&[vec![1.0; 784], vec![2.0; 784]]),
                &mut packed,
            )
            .unwrap();

            assert_eq!(
                shape,
                [2, 784],
                "batch dim first, then the model's own dims"
            );
            assert_eq!(packed.len(), 2 * 784);
        }

        #[rstest]
        #[case::empty_batch(ModelInfo::resnet().inputs.remove(0), vec![], "inputs is empty")]
        #[case::short_image(
            ModelInfo::resnet().inputs.remove(0),
            vec![vec![0.0; IMAGE_SIZE - 1]],
            "input size is incorrect"
        )]
        #[case::oversized_image(
            ModelInfo::resnet().inputs.remove(0),
            vec![vec![0.0; IMAGE_SIZE + 1]],
            "input size is incorrect"
        )]
        // The total fits two images, but neither individual image has the right size.
        #[case::valid_total_with_invalid_images(
            ModelInfo::resnet().inputs.remove(0),
            vec![vec![0.0; IMAGE_SIZE - 1], vec![0.0; IMAGE_SIZE + 1]],
            "input size is incorrect"
        )]
        #[case::image_sized_for_another_model(
            ModelInfo::mnist().inputs.remove(0),
            vec![vec![0.0; IMAGE_SIZE]],
            "input size is incorrect"
        )]
        fn rejects_images_that_do_not_match_the_input(
            #[case] input: TensorInfo,
            #[case] images: Vec<Vec<f32>>,
            #[case] expected_error: &str,
        ) {
            let packed = pack_inputs(&input, tensors(&images), &mut Vec::<f32>::new());

            assert_eq!(packed.unwrap_err(), expected_error);
        }

        #[test]
        fn a_second_batch_replaces_the_first_and_reuses_the_allocation() {
            let pixels = crate::model::ModelInfo::mnist().inputs.remove(0);
            let mut buffer: Vec<f32> = Vec::new();
            pack_inputs(
                &pixels,
                tensors(&[vec![1.0; 784], vec![2.0; 784]]),
                &mut buffer,
            )
            .unwrap();
            let allocation = buffer.as_ptr();

            let shape = pack_inputs(&pixels, tensors(&[vec![3.0; 784]]), &mut buffer).unwrap();

            assert_eq!(shape, [1, 784]);
            assert_eq!(buffer, vec![3.0; 784], "old rows must not survive");
            assert_eq!(
                buffer.as_ptr(),
                allocation,
                "a smaller batch must not reallocate"
            );
        }
    }
}
