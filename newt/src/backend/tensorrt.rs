use super::{ModelInstance, split_outputs};
use crate::engine::{Error, InferenceOutput};
use crate::model::{ModelInfo, TensorInfo};
use crate::tensor::{DataType, Dim, Shape, Tensor};
use bytes::Bytes;

#[cfg(target_endian = "big")]
compile_error!("the TensorRT backend assumes a little-endian host");

#[cxx::bridge]
mod ffi {
    struct TensorDesc {
        name: String,
        datatype: String,
        is_input: bool,
        shape: Vec<i64>,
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
    pub fn load(engine_path: &str) -> Result<Self, Error> {
        let bytes = std::fs::read(engine_path).map_err(|e| e.to_string())?;
        let engine = ffi::load_engine(&bytes).map_err(|e| explain_load_error(e.what()))?;
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for index in 0..ffi::io_tensor_count(&engine) {
            let desc = ffi::tensor_desc(&engine, index).map_err(|e| e.to_string())?;
            let datatype = DataType::parse(&desc.datatype)
                .ok_or_else(|| format!("{}: unsupported datatype {}", desc.name, desc.datatype))?;
            let tensor = TensorInfo::new(desc.name, datatype, &desc.shape)?;
            if desc.is_input {
                inputs.push(tensor)
            } else {
                outputs.push(tensor)
            }
        }
        let info = ModelInfo::from_lists(inputs, outputs)?;
        require_fixed_item_dims(&info)?;
        let max_batch = ffi::max_batch(&engine) as usize;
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
    fn submit(&mut self, inputs: Vec<Vec<Tensor>>) -> Result<(), Error> {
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
        let batch_sizes: Vec<usize> = inputs
            .first()
            .ok_or("batch has no inputs")?
            .iter()
            .map(|tensor| tensor.batch_size())
            .collect();
        let rows: usize = batch_sizes.iter().sum();
        if rows == 0 || rows > self.max_batch {
            return Err(format!("batch of {rows} does not fit the engine"));
        }
        let slot = self.next_slot;
        for (index, tensors) in inputs.iter().enumerate() {
            let item = tensors[0].shape().item();
            if tensors.iter().any(|tensor| tensor.shape().item() != item) {
                return Err("inputs have different item shapes".to_string());
            }
            let dims: Vec<i64> = std::iter::once(rows)
                .chain(item.iter().copied())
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
        self.in_flight.push_back((slot, batch_sizes));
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

fn explain_load_error(message: &str) -> Error {
    if cfg!(feature = "tensorrt-full") || message != "cannot deserialize engine" {
        return message.to_string();
    }
    format!(
        "{message}: the lean TensorRT runtime may lack what this engine needs, try the tensorrt-full image"
    )
}

fn require_fixed_item_dims(info: &ModelInfo) -> Result<(), Error> {
    match info
        .inputs
        .iter()
        .chain(&info.outputs)
        .find(|tensor| tensor.item.contains(&Dim::Any))
    {
        Some(tensor) => Err(format!(
            "{}: dynamic item dimensions are not supported on TensorRT yet",
            tensor.name
        )),
        None => Ok(()),
    }
}

#[cfg(all(test, feature = "ort-cuda"))]
mod tests {
    use super::*;
    use crate::backend::{OrtInstance, RunBatch};
    use crate::tensor::{resnet_tensors, tensors};

    const IMAGE: usize = 3 * 224 * 224;
    const MODEL_PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../model_repository/image_classifier/1/model.onnx"
    );
    const ENGINES: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../model_repository/image_classifier/1"
    );

    #[test]
    fn dynamic_item_dims_are_refused_until_profiles_are_supported() {
        let mut info = ModelInfo::resnet();
        info.inputs[0].item = vec![
            crate::tensor::Dim::Fixed(3),
            crate::tensor::Dim::Any,
            crate::tensor::Dim::Any,
        ];

        assert_eq!(
            require_fixed_item_dims(&info).unwrap_err(),
            "image: dynamic item dimensions are not supported on TensorRT yet"
        );
    }

    #[cfg(not(feature = "tensorrt-full"))]
    #[test]
    fn a_lean_build_points_to_the_full_image_when_an_engine_cannot_be_deserialized() {
        assert_eq!(
            explain_load_error("cannot deserialize engine"),
            "cannot deserialize engine: the lean TensorRT runtime may lack what this engine needs, try the tensorrt-full image"
        );
    }

    #[cfg(feature = "tensorrt-full")]
    #[test]
    fn a_full_build_keeps_the_deserialization_error() {
        assert_eq!(
            explain_load_error("cannot deserialize engine"),
            "cannot deserialize engine"
        );
    }

    #[test]
    fn other_load_errors_are_kept() {
        assert_eq!(
            explain_load_error("cannot create context"),
            "cannot create context"
        );
    }

    #[test]
    fn fixed_item_dims_are_accepted() {
        assert!(require_fixed_item_dims(&ModelInfo::resnet()).is_ok());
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
        TensorrtInstance::load(&format!("{ENGINES}/sm_75.{precision}.engine"))
            .expect("engine load failed")
    }

    fn infer(
        instance: &mut TensorrtInstance,
        inputs: Vec<Tensor>,
    ) -> Result<Vec<InferenceOutput>, Error> {
        instance.submit(vec![inputs])?;
        instance.collect()
    }

    #[test]
    #[ignore = "requires CUDA, TensorRT and the engines from part 1"]
    fn model_facts_come_from_the_engine() {
        let onnx = crate::onnx::read_model_info(MODEL_PATH).unwrap();
        for precision in ["fp32", "fp16"] {
            assert_eq!(
                trt(precision).info(),
                &onnx,
                "{precision} engine info differs from the ONNX file"
            );
        }
    }

    fn reference() -> Vec<InferenceOutput> {
        let info = crate::onnx::read_model_info(MODEL_PATH).unwrap();
        OrtInstance::load(MODEL_PATH, info)
            .unwrap()
            .run(vec![resnet_tensors(&images())])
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
            TensorrtInstance::load("/dev/null").is_err(),
            "empty engine accepted"
        );
        assert!(
            TensorrtInstance::load("/no/such/engine").is_err(),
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

        let refused = instance.submit(vec![resnet_tensors(&vec![vec![0.0; IMAGE]; too_many])]);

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

        instance.submit(vec![resnet_tensors(&[first])]).unwrap();
        instance.submit(vec![resnet_tensors(&[second])]).unwrap();
        let third_while_both_slots_are_busy = instance.submit(vec![resnet_tensors(&[third])]);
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
