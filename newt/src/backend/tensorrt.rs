use super::{ModelInstance, split_outputs};
use crate::engine::{Error, InferenceOutput};
use crate::model::{ModelInfo, TensorInfo};
use crate::tensor::Tensor;

#[cfg(target_endian = "big")]
compile_error!("the TensorRT backend assumes a little-endian host");

#[cxx::bridge]
mod ffi {
    struct TensorDesc {
        name: String,
        is_input: bool,
        shape: Vec<i64>,
    }

    unsafe extern "C++" {
        include!("trt/shim.h");

        type TrtEngine;

        fn load_engine(bytes: &[u8]) -> Result<UniquePtr<TrtEngine>>;
        fn input_buffer(e: Pin<&mut TrtEngine>) -> &mut [u8];
        fn output_buffer(e: &TrtEngine, index: usize) -> Result<&[f32]>;
        fn io_tensor_count(e: &TrtEngine) -> i32;
        fn infer(e: Pin<&mut TrtEngine>, batch: i32) -> Result<()>;
        fn tensor_desc(e: &TrtEngine, index: i32) -> Result<TensorDesc>;
        fn compute_capability() -> Result<String>;
    }
}

pub struct TensorrtInstance {
    engine: cxx::UniquePtr<ffi::TrtEngine>,
    info: ModelInfo,
    max_batch: usize,
}

impl TensorrtInstance {
    pub fn load(engine_path: &str) -> Result<Self, Error> {
        let bytes = std::fs::read(engine_path).map_err(|e| e.to_string())?;
        let engine = ffi::load_engine(&bytes).map_err(|e| e.to_string())?;
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for index in 0..ffi::io_tensor_count(&engine) {
            let desc = ffi::tensor_desc(&engine, index).map_err(|e| e.to_string())?;
            let tensor = TensorInfo {
                name: desc.name,
                datatype: "FP32".to_string(),
                shape: desc.shape,
            };
            if desc.is_input {
                inputs.push(tensor)
            } else {
                outputs.push(tensor)
            }
        }
        let info = ModelInfo::from_lists(inputs, outputs)?;
        let max_batch = ffi::output_buffer(&engine, 0)
            .map_err(|e| e.to_string())?
            .len()
            / info.outputs[0].item_len();
        Ok(Self {
            engine,
            info,
            max_batch,
        })
    }

    fn run_batch(&mut self, inputs: Vec<Tensor>) -> Result<Vec<InferenceOutput>, Error> {
        let item_bytes = 4 * self.info.input.item_len();
        let batch_size = inputs.len();

        let buffer = ffi::input_buffer(self.engine.pin_mut());
        if batch_size == 0 || batch_size * item_bytes > buffer.len() {
            return Err(format!("batch of {batch_size} does not fit the engine"));
        }
        for (input, slot) in inputs.iter().zip(buffer.chunks_exact_mut(item_bytes)) {
            if input.as_bytes().len() != item_bytes {
                return Err("input size is incorrect".to_string());
            }
            slot.copy_from_slice(input.as_bytes());
        }

        ffi::infer(self.engine.pin_mut(), batch_size as i32).map_err(|e| e.to_string())?;

        let mut results: Vec<InferenceOutput> = (0..batch_size)
            .map(|_| InferenceOutput {
                tensors: Vec::new(),
            })
            .collect();
        for (index, output_info) in self.info.outputs.iter().enumerate() {
            let len = batch_size * output_info.item_len();
            let data =
                ffi::output_buffer(&self.engine, index).map_err(|e| e.to_string())?[..len].to_vec();
            for (result, tensor) in
                results
                    .iter_mut()
                    .zip(split_outputs(output_info, data, batch_size)?)
            {
                result.tensors.push(tensor);
            }
        }
        Ok(results)
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }
}

impl ModelInstance for TensorrtInstance {
    fn infer(&mut self, inputs: Vec<Tensor>) -> Result<Vec<InferenceOutput>, Error> {
        if inputs.is_empty() {
            return Err("inputs is empty".to_string());
        }
        let mut outputs = Vec::with_capacity(inputs.len());
        let mut rest = inputs;
        while !rest.is_empty() {
            let tail = rest.split_off(rest.len().min(self.max_batch));
            outputs.extend(self.run_batch(rest)?);
            rest = tail;
        }
        Ok(outputs)
    }

    fn max_batch(&self) -> Option<usize> {
        Some(self.max_batch)
    }
}

pub fn compute_capability() -> Result<String, Error> {
    ffi::compute_capability().map_err(|e| e.to_string())
}

#[cfg(all(test, feature = "ort-cuda"))]
mod tests {
    use super::*;
    use crate::backend::{ModelInstance, OrtInstance};
    use crate::tensor::tensors;

    const IMAGE: usize = 3 * 224 * 224;
    const MODEL_PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../model_repository/image_classifier/1/model.onnx"
    );
    const ENGINES: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../model_repository/image_classifier/1"
    );

    fn images() -> Vec<Vec<f32>> {
        let ramp = (0..IMAGE).map(|i| (i % 257) as f32 / 128.0 - 1.0).collect();
        let wave = (0..IMAGE).map(|i| ((i as f32) * 0.001).sin()).collect();
        vec![vec![0.0; IMAGE], ramp, wave]
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 0.001 + 0.001 * b.abs()
    }

    fn argmax(row: &[f32]) -> usize {
        row.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    }

    fn trt(precision: &str) -> TensorrtInstance {
        TensorrtInstance::load(&format!("{ENGINES}/sm_75.{precision}.engine"))
            .expect("engine load failed")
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
            .infer(tensors(&images()))
            .unwrap()
    }

    #[test]
    #[ignore = "requires CUDA, TensorRT and the engines from part 1"]
    fn fp32_engine_matches_ort_cuda() {
        let expected = reference();
        let got = trt("fp32").infer(tensors(&images())).unwrap();
        assert_eq!(got.len(), expected.len());
        for (img, (row, want)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(row.tensors.len(), 1);
            assert_eq!(row.tensors[0].len(), 1000);
            for (class, (&a, &b)) in row.tensors[0].iter().zip(&want.tensors[0]).enumerate() {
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
        let got = trt("fp16").infer(tensors(&images())).unwrap();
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
            instance.infer(tensors(&[vec![0.0; IMAGE - 1]])).is_err(),
            "short image accepted"
        );
        let single = instance.infer(tensors(&vec![vec![0.0; IMAGE]; 8])).unwrap();
        assert_eq!(single.len(), 8, "instance unusable after errors");
    }

    #[test]
    #[ignore = "requires CUDA, TensorRT and the engines from part 1"]
    fn two_instances_on_two_threads_stay_correct() {
        let expected = trt("fp32").infer(tensors(&images())).unwrap();
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let expected = expected.clone();
                std::thread::spawn(move || {
                    let mut instance = trt("fp32");
                    for _ in 0..50 {
                        let got = instance.infer(tensors(&images())).unwrap();
                        for (row, want) in got.iter().zip(&expected) {
                            assert!(
                                row.tensors[0]
                                    .iter()
                                    .zip(&want.tensors[0])
                                    .all(|(&a, &b)| close(a, b)),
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
    fn batches_above_the_engine_max_are_split() {
        let mut instance = trt("fp32");
        let mut inputs = Vec::new();
        for _ in 0..7 {
            inputs.extend(tensors(&images()));
        }
        let one_by_one: Vec<InferenceOutput> = inputs
            .iter()
            .map(|img| instance.infer(vec![img.clone()]).unwrap().remove(0))
            .collect();
        let together = instance.infer(inputs).unwrap();
        assert_eq!(together.len(), 21, "a batch of 21 must give 21 outputs");
        for (i, (a, b)) in together.iter().zip(&one_by_one).enumerate() {
            assert!(
                a.tensors[0]
                    .iter()
                    .zip(&b.tensors[0])
                    .all(|(&x, &y)| close(x, y)),
                "item {i}: split batch differs from running it alone"
            );
        }
    }
}
