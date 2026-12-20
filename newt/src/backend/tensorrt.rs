use bytes::Bytes;

use super::{ModelInstance, split_outputs, stacked_dims};
use crate::{
    engine::{Error, InferenceOutput},
    grpc::proto::ModelConfig,
    model::{AUTOFILLED_MAX_BATCH, DeclaredTensor, ModelInfo},
    tensor::{DataType, Shape, Tensor},
};

#[cfg(target_endian = "big")]
compile_error!("the TensorRT backend assumes a little-endian host");

#[cxx::bridge]
mod ffi {
    struct TensorDesc {
        name: String,
        datatype: String,
        is_input: bool,
        shape: Vec<i64>,
        min: Vec<i64>,
        max: Vec<i64>,
    }

    unsafe extern "C++" {
        include!("trt/shim.h");

        type TrtEngine;

        fn load_engine(bytes: &[u8]) -> Result<UniquePtr<TrtEngine>>;
        fn input_buffer(e: Pin<&mut TrtEngine>, slot: u32, index: usize) -> &mut [u8];
        fn output_buffer(e: &TrtEngine, slot: u32, index: usize) -> Result<&[u8]>;
        fn io_tensor_count(e: &TrtEngine) -> i32;
        fn set_input_shape(e: Pin<&mut TrtEngine>, index: usize, dims: &[i64]) -> Result<()>;
        fn enqueue(e: Pin<&mut TrtEngine>, slot: u32) -> Result<()>;
        fn output_dims(e: &TrtEngine, slot: u32, index: usize) -> Result<Vec<i64>>;
        fn max_batch(e: &TrtEngine) -> i32;
        fn is_done(e: &TrtEngine, slot: u32) -> bool;
        fn wait(e: &TrtEngine, slot: u32) -> Result<()>;
        fn tensor_desc(e: &TrtEngine, index: i32) -> Result<TensorDesc>;
        fn compute_capability() -> Result<String>;
        fn tensorrt_version() -> String;
    }
}

const SLOTS: u32 = 2;

pub struct TensorrtInstance {
    engine: cxx::UniquePtr<ffi::TrtEngine>,
    info: ModelInfo,
    max_batch: usize,
    in_flight: std::collections::VecDeque<(u32, Vec<usize>)>,
    next_slot: u32,
}

impl TensorrtInstance {
    pub fn load(engine_path: &str, config: &ModelConfig) -> Result<Self, Error> {
        let bytes = std::fs::read(engine_path).map_err(|e| e.to_string())?;
        let engine = ffi::load_engine(&bytes)
            .map_err(|e| explain_load_error(e.what(), &ffi::tensorrt_version()))?;
        let max_batch = ffi::max_batch(&engine) as usize;
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut profiles = Vec::new();
        for index in 0..ffi::io_tensor_count(&engine) {
            let desc = ffi::tensor_desc(&engine, index).map_err(|e| e.to_string())?;
            let datatype = DataType::parse(&desc.datatype)
                .ok_or_else(|| format!("{}: unsupported datatype {}", desc.name, desc.datatype))?;
            let tensor = DeclaredTensor {
                name: desc.name,
                datatype,
                dims: desc.shape,
            };
            if desc.is_input {
                inputs.push(tensor);
                profiles.push((desc.min, desc.max));
            } else {
                outputs.push(tensor);
            }
        }
        let mut info =
            ModelInfo::from_model(inputs, outputs, config, AUTOFILLED_MAX_BATCH.min(max_batch))?;
        let batch_dims = usize::from(info.batched);
        for (input, (min, max)) in info.inputs.iter_mut().zip(profiles) {
            *input = input
                .clone()
                .bounded_by(&min[batch_dims..], &max[batch_dims..]);
        }
        Ok(Self {
            engine,
            info,
            max_batch,
            in_flight: std::collections::VecDeque::new(),
            next_slot: 0,
        })
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }
}

impl ModelInstance for TensorrtInstance {
    fn submit(&mut self, inputs: Vec<Vec<Tensor>>, rows: Vec<usize>) -> Result<(), Error> {
        if self.in_flight.len() == SLOTS as usize {
            return Err("both slots are in use".to_string());
        }
        if inputs.len() != self.info.inputs.len() {
            return Err(format!(
                "expected {} inputs, got {}",
                self.info.inputs.len(),
                inputs.len()
            ));
        }
        let total: usize = rows.iter().sum();
        if self.info.batched && (total == 0 || total > self.max_batch) {
            return Err(format!("batch of {total} does not fit the engine"));
        }
        let slot = self.next_slot;
        for (index, tensors) in inputs.iter().enumerate() {
            let dims: Vec<i64> = stacked_dims(tensors)?
                .into_iter()
                .map(|dim| dim as i64)
                .collect();
            ffi::set_input_shape(self.engine.pin_mut(), index, &dims).map_err(|e| e.to_string())?;
            let buffer = ffi::input_buffer(self.engine.pin_mut(), slot, index);
            let mut offset = 0;
            for tensor in tensors {
                let bytes = tensor.as_bytes();
                let end = offset + bytes.len();
                if end > buffer.len() {
                    return Err("input larger than its buffer".to_string());
                }
                buffer[offset..end].copy_from_slice(bytes);
                offset = end;
            }
        }
        ffi::enqueue(self.engine.pin_mut(), slot).map_err(|e| e.to_string())?;
        self.in_flight.push_back((slot, rows));
        self.next_slot = (slot + 1) % SLOTS;
        Ok(())
    }

    fn ready(&self) -> bool {
        self.in_flight
            .front()
            .is_some_and(|&(slot, _)| ffi::is_done(&self.engine, slot))
    }

    fn collect(&mut self) -> Result<Vec<InferenceOutput>, Error> {
        let (slot, batch_sizes) = self.in_flight.pop_front().ok_or("no batch was submitted")?;
        ffi::wait(&self.engine, slot).map_err(|e| e.to_string())?;
        let mut results: Vec<InferenceOutput> = (0..batch_sizes.len())
            .map(|_| InferenceOutput {
                tensors: Vec::new(),
            })
            .collect();
        for (index, output_info) in self.info.outputs.iter().enumerate() {
            let dims = ffi::output_dims(&self.engine, slot, index).map_err(|e| e.to_string())?;
            let shape = Shape::new(
                dims.into_iter()
                    .map(usize::try_from)
                    .collect::<Result<_, _>>()
                    .map_err(|_| format!("{}: negative output dimension", output_info.name))?,
            );
            let len = shape.element_count() * output_info.datatype.size();
            let data =
                &ffi::output_buffer(&self.engine, slot, index).map_err(|e| e.to_string())?[..len];
            for (result, tensor) in results.iter_mut().zip(split_outputs(
                output_info.datatype,
                Bytes::copy_from_slice(data),
                &shape,
                &batch_sizes,
                self.info.batched,
            )?) {
                result.tensors.push(tensor);
            }
        }
        Ok(results)
    }

    fn depth(&self) -> usize {
        SLOTS as usize
    }

    fn max_batch(&self) -> Option<usize> {
        Some(self.max_batch)
    }
}

pub fn compute_capability() -> Result<String, Error> {
    ffi::compute_capability().map_err(|e| e.to_string())
}

fn explain_load_error(message: &str, version: &str) -> Error {
    if message != "cannot deserialize engine" {
        return message.to_string();
    }
    if cfg!(feature = "tensorrt-full") {
        format!(
            "{message}: this image runs TensorRT {version}, build the engine with TensorRT {version}"
        )
    } else {
        format!(
            "{message}: this image runs the lean TensorRT {version} runtime, build the engine with TensorRT {version} \
             and --versionCompatible --excludeLeanRuntime (without those flags, use the tensorrt-full image)"
        )
    }
}

#[cfg(all(test, feature = "ort-cuda"))]
mod tests {
    use super::*;
    use crate::{
        backend::{OrtInstance, RunBatch},
        test_util::{resnet_tensors, tensors},
    };

    const IMAGE: usize = 3 * 224 * 224;
    const MODEL_PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../model_repository/image_classifier/1/model.onnx"
    );
    const ENGINES: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../model_repository/image_classifier/1"
    );

    #[cfg(not(feature = "tensorrt-full"))]
    #[test]
    fn a_lean_build_says_how_to_build_an_engine_it_can_deserialize() {
        assert_eq!(
            explain_load_error("cannot deserialize engine", "10.14.1"),
            "cannot deserialize engine: this image runs the lean TensorRT 10.14.1 runtime, build the engine with TensorRT 10.14.1 \
             and --versionCompatible --excludeLeanRuntime (without those flags, use the tensorrt-full image)"
        );
    }

    #[cfg(feature = "tensorrt-full")]
    #[test]
    fn a_full_build_names_the_tensorrt_version_to_build_with() {
        assert_eq!(
            explain_load_error("cannot deserialize engine", "10.14.1"),
            "cannot deserialize engine: this image runs TensorRT 10.14.1, build the engine with TensorRT 10.14.1"
        );
    }

    #[test]
    fn other_load_errors_are_kept() {
        assert_eq!(
            explain_load_error("cannot create context", "10.14.1"),
            "cannot create context"
        );
    }

    #[test]
    fn the_version_is_the_one_newt_was_built_against() {
        let version = ffi::tensorrt_version();
        assert_eq!(version.split('.').count(), 3, "{version}");
        assert!(version.starts_with("10."), "{version}");
    }

    fn images() -> Vec<Vec<f32>> {
        let ramp = (0..IMAGE).map(|i| (i % 257) as f32 / 128.0 - 1.0).collect();
        let wave = (0..IMAGE).map(|i| ((i as f32) * 0.001).sin()).collect();
        vec![vec![0.0; IMAGE], ramp, wave]
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 0.001 + 0.001 * b.abs()
    }

    fn argmax(row: &Tensor) -> usize {
        row.f32s()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0
    }

    fn trt(precision: &str) -> TensorrtInstance {
        TensorrtInstance::load(
            &format!("{ENGINES}/sm_75.{precision}.engine"),
            &crate::test_util::batched_config(8),
        )
        .expect("engine load failed")
    }

    fn infer(
        instance: &mut TensorrtInstance,
        inputs: Vec<Tensor>,
    ) -> Result<Vec<InferenceOutput>, Error> {
        let rows = inputs
            .iter()
            .map(|tensor| tensor.shape().dims()[0])
            .collect();
        instance.submit(vec![inputs], rows)?;
        instance.collect()
    }

    #[test]
    #[ignore = "requires CUDA, TensorRT and the engines from part 1"]
    fn model_facts_come_from_the_engine() {
        let onnx =
            crate::backend::onnx::read_model_info(MODEL_PATH, &crate::test_util::batched_config(8))
                .unwrap();
        for precision in ["fp32", "fp16"] {
            assert_eq!(
                trt(precision).info(),
                &onnx,
                "{precision} engine info differs from the ONNX file"
            );
        }
    }

    fn reference() -> Vec<InferenceOutput> {
        let info =
            crate::backend::onnx::read_model_info(MODEL_PATH, &crate::test_util::batched_config(8))
                .unwrap();
        OrtInstance::load(MODEL_PATH, info)
            .unwrap()
            .run(vec![resnet_tensors(&images())], &vec![1; images().len()])
            .unwrap()
    }

    #[test]
    #[ignore = "requires CUDA, TensorRT and the engines from part 1"]
    fn fp32_engine_matches_ort_cuda() {
        let expected = reference();
        let got = infer(&mut trt("fp32"), resnet_tensors(&images())).unwrap();
        assert_eq!(got.len(), expected.len());
        for (img, (row, want)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(row.tensors.len(), 1);
            assert_eq!(row.tensors[0].f32s().count(), 1000);
            for (class, (a, b)) in row.tensors[0]
                .f32s()
                .zip(want.tensors[0].f32s())
                .enumerate()
            {
                assert!(
                    close(a, b),
                    "image {img} class {class}: tensorrt {a}, ort {b}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA, TensorRT and the engines from part 1"]
    fn fp16_engine_keeps_top1() {
        let expected = reference();
        let got = infer(&mut trt("fp16"), resnet_tensors(&images())).unwrap();
        for (img, (row, want)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(
                argmax(&row.tensors[0]),
                argmax(&want.tensors[0]),
                "image {img}: top-1 differs"
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA, TensorRT and the engines from part 1"]
    fn errors_are_results_not_crashes() {
        assert!(
            TensorrtInstance::load("/dev/null", &crate::test_util::batched_config(8)).is_err(),
            "empty engine accepted"
        );
        assert!(
            TensorrtInstance::load("/no/such/engine", &crate::test_util::batched_config(8))
                .is_err(),
            "missing file accepted"
        );

        let mut instance = trt("fp32");
        assert!(
            infer(&mut instance, tensors(&[vec![0.0; IMAGE - 1]])).is_err(),
            "short image accepted"
        );
        let single = infer(&mut instance, resnet_tensors(&vec![vec![0.0; IMAGE]; 8])).unwrap();
        assert_eq!(single.len(), 8, "instance unusable after errors");
    }

    #[test]
    #[ignore = "requires CUDA, TensorRT and the engines from part 1"]
    fn two_instances_on_two_threads_stay_correct() {
        let expected = infer(&mut trt("fp32"), resnet_tensors(&images())).unwrap();
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let expected = expected.clone();
                std::thread::spawn(move || {
                    let mut instance = trt("fp32");
                    for _ in 0..50 {
                        let got = infer(&mut instance, resnet_tensors(&images())).unwrap();
                        for (row, want) in got.iter().zip(&expected) {
                            assert!(
                                row.tensors[0]
                                    .f32s()
                                    .zip(want.tensors[0].f32s())
                                    .all(|(a, b)| close(a, b)),
                                "instances mixed up results"
                            );
                        }
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    #[ignore = "requires CUDA, TensorRT and the engines from part 1"]
    fn a_batch_above_the_engine_maximum_is_refused() {
        let mut instance = trt("fp32");
        let too_many = instance.max_batch().unwrap() + 1;

        let refused = instance.submit(
            vec![resnet_tensors(&vec![vec![0.0; IMAGE]; too_many])],
            vec![1; too_many],
        );

        assert_eq!(
            refused.unwrap_err(),
            format!("batch of {too_many} does not fit the engine")
        );
        let after = infer(&mut instance, resnet_tensors(&images())).unwrap();
        assert_eq!(
            after.len(),
            images().len(),
            "instance unusable after the refusal"
        );
    }

    #[test]
    #[ignore = "requires CUDA, TensorRT and the engines from part 1"]
    fn two_batches_in_flight_come_back_in_submission_order() {
        let mut instance = trt("fp32");
        let [first, second, third] = images().try_into().unwrap();
        let first_alone =
            infer(&mut instance, resnet_tensors(std::slice::from_ref(&first))).unwrap();
        let second_alone =
            infer(&mut instance, resnet_tensors(std::slice::from_ref(&second))).unwrap();

        instance
            .submit(vec![resnet_tensors(&[first])], vec![1])
            .unwrap();
        instance
            .submit(vec![resnet_tensors(&[second])], vec![1])
            .unwrap();
        let third_while_both_slots_are_busy =
            instance.submit(vec![resnet_tensors(&[third])], vec![1]);
        let first_back = instance.collect().unwrap();
        let second_back = instance.collect().unwrap();

        assert_eq!(
            third_while_both_slots_are_busy.unwrap_err(),
            "both slots are in use"
        );
        for (back, alone) in [(first_back, first_alone), (second_back, second_alone)] {
            assert!(
                back[0].tensors[0]
                    .f32s()
                    .zip(alone[0].tensors[0].f32s())
                    .all(|(a, b)| close(a, b)),
                "a batch came back with another batch's outputs"
            );
        }
    }
}
