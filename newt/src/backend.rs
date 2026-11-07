use crate::engine::{Error, Tensor};
use crate::model::{ModelInfo, TensorInfo};

#[cfg(feature = "ort")]
mod onnxruntime;

#[cfg(all(feature = "tract", not(feature = "ort")))]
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
pub fn pack_inputs(
    expected: &TensorInfo,
    inputs: Vec<Tensor>,
) -> Result<(Vec<usize>, Vec<f32>), Error> {
    if inputs.is_empty() {
        return Err("inputs is empty".to_string());
    }
    let batch_size = inputs.len();
    let capacity = batch_size * expected.item_len();
    let mut output = Vec::with_capacity(capacity);
    for image in inputs {
        if image.len() != expected.item_len() {
            return Err("image size is incorrect".to_string());
        }
        output.extend(image);
    }
    let mut shape = vec![batch_size];
    shape.extend(expected.shape[1..].iter().map(|&dim| dim as usize));
    Ok((shape, output))
}

pub fn split_outputs(
    expected: &TensorInfo,
    batched_outputs: Tensor,
    batch_size: usize,
) -> Result<Vec<Tensor>, Error> {
    if batch_size == 0 {
        return Err("batch size is zero".to_string());
    }
    if batched_outputs.len() != batch_size * expected.item_len() {
        return Err("buffer length is incorrect".to_string());
    }
    Ok(batched_outputs
        .chunks_exact(expected.item_len())
        .map(|chunk| chunk.to_vec())
        .collect())
}

pub trait ModelInstance {
    fn infer(&mut self, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Error>;

    fn max_batch(&self) -> Option<usize> {
        None
    }
}

impl<F> ModelInstance for F
where
    F: FnMut(Vec<Tensor>) -> Result<Vec<Tensor>, Error>,
{
    fn infer(&mut self, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Error> {
        self(inputs)
    }
}

impl ModelInstance for Box<dyn ModelInstance> {
    fn infer(&mut self, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Error> {
        (**self).infer(inputs)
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
            (Box::new(instance), info)
        }
        #[cfg(all(feature = "tract", not(feature = "ort")))]
        "onnxruntime_onnx" => {
            let path = entry.version_dir.join("model.onnx");
            let path = path.to_string_lossy();
            let info = crate::onnx::read_model_info(&path)?;
            let instance = TractInstance::load(&path, info.clone()).map_err(|e| e.to_string())?;
            (Box::new(instance), info)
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

        #[test]
        fn single_image_keeps_its_thousand_scores() {
            let scores: Vec<f32> = (0..1000).map(|value| value as f32).collect();
            let expected = scores.clone();
            let outputs =
                split_outputs(&crate::model::ModelInfo::resnet().output, scores, 1).unwrap();
            assert_eq!(outputs, vec![expected]);
        }

        #[test]
        fn multiple_images_keep_row_order_and_all_scores() {
            let scores: Vec<f32> = (0..3000).map(|value| value as f32).collect();
            let outputs =
                split_outputs(&crate::model::ModelInfo::resnet().output, scores, 3).unwrap();
            assert_eq!(outputs.len(), 3);
            for (row, scores) in outputs.iter().enumerate() {
                assert_eq!(scores.len(), 1000);
                for (column, &score) in scores.iter().enumerate() {
                    assert_eq!(score, (row * 1000 + column) as f32);
                }
            }
        }

        #[test]
        fn zero_batch_size_is_rejected() {
            assert!(
                split_outputs(&crate::model::ModelInfo::resnet().output, Vec::new(), 0).is_err()
            );
        }

        #[test]
        fn missing_scores_are_rejected() {
            assert!(
                split_outputs(
                    &crate::model::ModelInfo::resnet().output,
                    vec![0.0; 1999],
                    2
                )
                .is_err()
            );
        }

        #[test]
        fn extra_scores_are_rejected() {
            assert!(
                split_outputs(
                    &crate::model::ModelInfo::resnet().output,
                    vec![0.0; 2001],
                    2
                )
                .is_err()
            );
        }

        #[test]
        fn follows_another_model_signature() {
            let probs = crate::model::ModelInfo::mnist().output;
            let scores: Vec<f32> = (0..20).map(|value| value as f32).collect();

            let outputs = split_outputs(&probs, scores, 2).unwrap();

            assert_eq!(
                outputs,
                vec![
                    (0..10).map(|v| v as f32).collect::<Vec<_>>(),
                    (10..20).map(|v| v as f32).collect()
                ]
            );
        }

        #[test]
        fn rejects_scores_sized_for_another_model() {
            let probs = crate::model::ModelInfo::mnist().output;

            let outputs = split_outputs(&probs, vec![0.0; 2 * 1000], 2);

            assert!(outputs.is_err());
        }
    }

    #[cfg(any(feature = "ort", feature = "tract"))]
    mod pack_inputs {

        use crate::backend::pack_inputs;

        const IMAGE_SIZE: usize = 3 * 224 * 224;

        #[test]
        fn single_image_has_batch_dimension_and_preserves_values() {
            let input: Vec<f32> = (0..IMAGE_SIZE).map(|n| n as f32).collect();
            let expected = input.clone();
            let (shape, packed) =
                pack_inputs(&crate::model::ModelInfo::resnet().input, vec![input]).unwrap();
            assert_eq!(shape, [1, 3, 224, 224]);
            assert_eq!(packed, expected);
        }

        #[test]
        fn multiple_images_are_concatenated_in_request_order() {
            let (shape, packed) = pack_inputs(
                &crate::model::ModelInfo::resnet().input,
                vec![
                    vec![1.0; IMAGE_SIZE],
                    vec![2.0; IMAGE_SIZE],
                    vec![3.0; IMAGE_SIZE],
                ],
            )
            .unwrap();
            assert_eq!(shape, [3, 3, 224, 224]);
            assert_eq!(packed.len(), 3 * IMAGE_SIZE);
            for (index, image) in packed.as_chunks::<IMAGE_SIZE>().0.iter().enumerate() {
                assert!(image.iter().all(|&value| value == (index + 1) as f32));
            }
        }

        #[test]
        fn empty_batch_is_rejected() {
            assert!(pack_inputs(&crate::model::ModelInfo::resnet().input, Vec::new()).is_err());
        }

        #[test]
        fn short_image_is_rejected() {
            assert!(
                pack_inputs(
                    &crate::model::ModelInfo::resnet().input,
                    vec![vec![0.0; IMAGE_SIZE - 1]]
                )
                .is_err()
            );
        }

        #[test]
        fn oversized_image_is_rejected() {
            assert!(
                pack_inputs(
                    &crate::model::ModelInfo::resnet().input,
                    vec![vec![0.0; IMAGE_SIZE + 1]]
                )
                .is_err()
            );
        }

        #[test]
        fn valid_total_length_does_not_hide_invalid_individual_images() {
            // The total fits two images, but neither individual image has the right size.
            assert!(
                pack_inputs(
                    &crate::model::ModelInfo::resnet().input,
                    vec![vec![0.0; IMAGE_SIZE - 1], vec![0.0; IMAGE_SIZE + 1],]
                )
                .is_err()
            );
        }

        #[test]
        fn follows_another_model_signature() {
            let pixels = crate::model::ModelInfo::mnist().input;

            let (shape, packed) =
                pack_inputs(&pixels, vec![vec![1.0; 784], vec![2.0; 784]]).unwrap();

            assert_eq!(
                shape,
                [2, 784],
                "batch dim first, then the model's own dims"
            );
            assert_eq!(packed.len(), 2 * 784);
        }

        #[test]
        fn rejects_an_image_sized_for_another_model() {
            let pixels = crate::model::ModelInfo::mnist().input;

            let packed = pack_inputs(&pixels, vec![vec![0.0; IMAGE_SIZE]]);

            assert!(packed.is_err());
        }
    }
}
