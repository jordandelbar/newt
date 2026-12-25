use super::{RunBatch, pack_inputs, split_outputs};
use crate::{
    engine::{Error, InferenceOutput},
    model::ModelInfo,
    tensor::{Element, Shape, Tensor, with_element},
};

fn environment() -> ort::Result<ort::environment::Environment> {
    static ENV: std::sync::OnceLock<Result<ort::environment::Environment, String>> =
        std::sync::OnceLock::new();
    ENV.get_or_init(|| ort::init().build().map_err(|e| e.to_string()))
        .clone()
        .map_err(ort::Error::new)
}

#[cfg(feature = "ort-cuda")]
fn arena_strategy(info: &ModelInfo) -> ort::ep::ArenaExtendStrategy {
    if info.max_batch > 1 || info.has_dynamic_item_dims() {
        ort::ep::ArenaExtendStrategy::NextPowerOfTwo
    } else {
        ort::ep::ArenaExtendStrategy::SameAsRequested
    }
}

pub struct OrtInstance {
    session: ort::session::Session,
    info: ModelInfo,
    buffers: Vec<Box<dyn std::any::Any + Send>>,
}

impl OrtInstance {
    pub fn load(model_path: &str, info: ModelInfo) -> ort::Result<Self> {
        let env = environment()?;
        let mut builder = ort::session::Session::builder(&env)?;
        #[cfg(feature = "ort-cuda")]
        {
            builder = builder.with_execution_providers([ort::ep::CUDA::default()
                .with_arena_extend_strategy(arena_strategy(&info))
                .build()
                .error_on_failure()])?;
        }
        let session = builder.commit_from_file(model_path)?;
        let buffers = info
            .inputs
            .iter()
            .map(|_| Box::new(()) as Box<dyn std::any::Any + Send>)
            .collect();
        Ok(Self {
            session,
            info,
            buffers,
        })
    }
}

fn output_bytes<T: Element + ort::value::PrimitiveTensorElementType>(
    value: &ort::value::DynValue,
) -> Result<(Shape, bytes::Bytes), Error> {
    let (dims, data) = value.try_extract_tensor::<T>().map_err(|e| e.to_string())?;
    let shape = Shape::new(dims.iter().map(|&dim| dim as usize).collect());
    Ok((shape, T::write(data)))
}

fn pack_one<'a, T: Element + ort::value::PrimitiveTensorElementType>(
    tensors: Vec<Tensor>,
    buffer: &'a mut Box<dyn std::any::Any + Send>,
) -> Result<ort::session::SessionInputValue<'a>, Error> {
    if !buffer.is::<Vec<T>>() {
        *buffer = Box::new(Vec::<T>::new());
    }
    let buffer = buffer.downcast_mut::<Vec<T>>().expect("set just above");
    let shape = pack_inputs(tensors, buffer)?;
    let tensor = ort::value::TensorRef::from_array_view((shape.dims().to_vec(), buffer.as_slice()))
        .map_err(|error| error.to_string())?;
    Ok(tensor.into())
}

impl RunBatch for OrtInstance {
    fn run(
        &mut self,
        inputs: Vec<Vec<Tensor>>,
        rows: &[usize],
    ) -> Result<Vec<InferenceOutput>, Error> {
        if inputs.len() != self.info.inputs.len() {
            return Err(format!(
                "expected {} inputs, got {}",
                self.info.inputs.len(),
                inputs.len()
            ));
        }

        let mut values = Vec::with_capacity(inputs.len());
        for ((expected, tensors), buffer) in
            self.info.inputs.iter().zip(inputs).zip(&mut self.buffers)
        {
            let packed = with_element!(expected.datatype, T => pack_one::<T>(tensors, buffer))?;
            values.push((expected.name.as_str(), packed));
        }
        let outputs = self
            .session
            .run(values)
            .map_err(|error| error.to_string())?;

        let mut results: Vec<InferenceOutput> = (0..rows.len())
            .map(|_| InferenceOutput {
                tensors: Vec::new(),
            })
            .collect();

        for output_info in &self.info.outputs {
            let output_tensor = outputs
                .get(output_info.name.as_str())
                .ok_or_else(|| format!("missing output {}", output_info.name))?;

            let (shape, bytes) =
                with_element!(output_info.datatype, U => output_bytes::<U>(output_tensor))?;
            let slices =
                split_outputs(output_info.datatype, bytes, &shape, rows, self.info.batched)?;

            for (result, tensor) in results.iter_mut().zip(slices) {
                result.tensors.push(tensor)
            }
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{resnet_tensors, tensors};

    #[cfg(feature = "ort-cuda")]
    mod arena {
        use ort::ep::ArenaExtendStrategy;

        use super::*;

        #[test]
        fn fixed_models_get_exactly_the_requested_blocks() {
            let info = ModelInfo {
                max_batch: 1,
                ..ModelInfo::resnet()
            };
            assert!(matches!(
                arena_strategy(&info),
                ArenaExtendStrategy::SameAsRequested
            ));
        }

        #[test]
        fn batched_models_grow_the_arena_by_powers_of_two() {
            assert!(matches!(
                arena_strategy(&ModelInfo::resnet()),
                ArenaExtendStrategy::NextPowerOfTwo
            ));
        }

        #[test]
        fn dynamic_models_grow_the_arena_by_powers_of_two() {
            let mut info = ModelInfo {
                max_batch: 1,
                ..ModelInfo::resnet()
            };
            info.inputs[0].item[1] = crate::tensor::Dim::Any;
            assert!(matches!(
                arena_strategy(&info),
                ArenaExtendStrategy::NextPowerOfTwo
            ));
        }
    }

    mod real_model {
        use super::*;
        use crate::backend::RunBatch;

        const IMAGE: usize = 3 * 224 * 224;
        const MODEL_PATH: &str = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../model_repository/image_classifier/1/model.onnx"
        );

        fn backend_name() -> &'static str {
            if cfg!(feature = "ort-cuda") {
                "ort-cuda"
            } else {
                "ort-cpu"
            }
        }

        fn fixed_image() -> Vec<f32> {
            (0..IMAGE).map(|i| (i % 257) as f32 / 128.0 - 1.0).collect()
        }

        fn close(a: f32, b: f32) -> bool {
            (a - b).abs() <= 0.001 + 0.001 * b.abs()
        }

        #[test]
        #[ignore = "requires the local ResNet model (and CUDA for ort-cuda)"]
        fn ort_backend_batches_like_single_images_and_survives_bad_input() {
            let mut instance = OrtInstance::load(
                MODEL_PATH,
                crate::backend::onnx::read_model_info(
                    MODEL_PATH,
                    &crate::test_util::batched_config(8),
                )
                .unwrap(),
            )
            .expect("model setup failed");
            let first = vec![0.0; IMAGE];
            let second = fixed_image();
            let first_alone = instance
                .run(vec![resnet_tensors(std::slice::from_ref(&first))], &[1])
                .unwrap();
            let second_alone = instance
                .run(vec![resnet_tensors(std::slice::from_ref(&second))], &[1])
                .unwrap();
            let together = instance
                .run(vec![resnet_tensors(&[first, second.clone()])], &[1, 1])
                .unwrap();
            assert_eq!(together.len(), 2);
            for (row, alone) in together
                .iter()
                .zip([&first_alone[0].tensors[0], &second_alone[0].tensors[0]])
            {
                assert_eq!(row.tensors.len(), 1);
                let row: Vec<f32> = row.tensors[0].f32s().collect();
                assert_eq!(row.len(), 1000);
                for (class, (a, b)) in row.into_iter().zip(alone.f32s()).enumerate() {
                    assert!(
                        a.is_finite() && close(a, b),
                        "class {class}: batched {a}, alone {b}"
                    );
                }
            }
            assert!(
                instance
                    .run(vec![tensors(&[vec![0.0; IMAGE - 1]])], &[1])
                    .is_err(),
                "short image accepted"
            );
            let again = instance.run(vec![resnet_tensors(&[second])], &[1]).unwrap();
            assert!(
                again[0].tensors[0]
                    .f32s()
                    .zip(second_alone[0].tensors[0].f32s())
                    .all(|(a, b)| close(a, b)),
                "session poisoned"
            );

            // Same folder integration tests used (target/tmp), so check.sh can compare the builds.
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp");
            std::fs::create_dir_all(&dir).unwrap();
            let out = dir.join(format!("logits-{}.txt", backend_name()));
            let text: Vec<String> = second_alone[0].tensors[0]
                .f32s()
                .map(|v| v.to_string())
                .collect();
            std::fs::write(&out, text.join("\n")).unwrap();
        }
    }

    #[cfg(feature = "ort-cuda")]
    mod gpu_placement {
        use ort::session::RunOptions;

        use super::*;
        use crate::backend::pack_inputs;

        #[test]
        #[ignore = "requires the local ResNet model, CUDA, cuDNN and python3"]
        fn actual_session_executes_convolutions_on_cuda() {
            let model_path = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../model_repository/image_classifier/1/model.onnx"
            );
            let env = environment().unwrap();
            let mut session = ort::session::Session::builder(&env)
                .unwrap()
                .with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])
                .unwrap()
                .commit_from_file(model_path)
                .expect("model setup failed");
            let prefix =
                std::env::temp_dir().join(format!("inference-placement-{}", std::process::id()));
            let mut options = RunOptions::new().unwrap();
            options.enable_profiling(&prefix).unwrap();
            let mut data: Vec<f32> = Vec::new();
            let shape = pack_inputs(
                vec![Tensor::from_f32(
                    &vec![0.0; 3 * 224 * 224],
                    vec![1, 3, 224, 224],
                )],
                &mut data,
            )
            .unwrap();
            let input = ort::value::Tensor::from_array((shape.dims().to_vec(), data)).unwrap();
            {
                let outputs = session
                    .run_with_options(ort::inputs!["image" => input], &options)
                    .expect("profiled inference failed");
                let (shape, values) = outputs
                    .get("logits")
                    .unwrap()
                    .try_extract_tensor::<f32>()
                    .unwrap();
                assert_eq!(shape[..], [1, 1000]);
                assert!(values.iter().all(|value| value.is_finite()));
            }
            let result = std::process::Command::new("python3")
                .arg("-c")
                .arg(r#"
        import collections, glob, json, sys
        paths = glob.glob(sys.argv[1] + '_*.json')
        assert len(paths) == 1, f'expected one run profile, found {paths}'
        with open(paths[0]) as source:
            events = json.load(source)
        nodes = [event for event in events if event.get('cat') == 'Node'
                 and event.get('args', {}).get('provider')]
        assert nodes, 'profile contains no provider-attributed node execution'
        providers = collections.Counter(event['args']['provider'] for event in nodes)
        convs = [event for event in nodes if 'Conv' in event['args'].get('op_name', '')]
        assert convs, 'profile contains no convolution execution'
        assert all(event['args']['provider'] == 'CUDAExecutionProvider' for event in convs), \
            'one or more convolutions executed outside CUDA'
        compute = [event for event in nodes if not event['args'].get('op_name', '').startswith('Memcpy')]
        print('Executed nodes by provider:', dict(providers))
        print('CUDA convolutions:', len(convs))
        print('Compute nodes by provider:', dict(collections.Counter(event['args']['provider'] for event in compute)))
        print('Profile:', paths[0])
        "#)
                .arg(&prefix)
                .output()
                .expect("python3 is required to inspect the profile");
            println!("{}", String::from_utf8_lossy(&result.stdout));
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
    }
}
