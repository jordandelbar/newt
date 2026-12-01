use super::{RunBatch, pack_inputs, split_outputs};
use crate::{
    engine::{Error, InferenceOutput},
    model::ModelInfo,
    tensor::{DataType, Element, Tensor, with_element},
};
use half::bf16;
use tract_onnx::prelude::tract_linalg::multithread::{Executor, set_default_executor};
use tract_onnx::prelude::*;

// TODO: should be dynamic
const THREADS: usize = 4;

pub struct TractInstance {
    model: Arc<TypedRunnableModel>,
    info: ModelInfo,
    input: Box<dyn std::any::Any + Send>,
}

impl TractInstance {
    pub fn load(model_path: &str, info: ModelInfo) -> TractResult<Self> {
        let mut tensors = std::iter::once(&info.input).chain(&info.outputs);
        if let Some(t) = tensors.find(|t| t.datatype == DataType::Bf16) {
            return Err(TractError::msg(format!(
                "{}: unsupported datatype BF16",
                t.name
            )));
        }
        set_default_executor(Executor::multithread(THREADS)); // process-wide
        let model = tract_onnx::onnx()
            .model_for_path(model_path)?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self {
            model,
            info,
            input: Box::new(()),
        })
    }

    fn run_typed<T: TractElement>(
        &mut self,
        inputs: Vec<Tensor>,
    ) -> Result<Vec<InferenceOutput>, Error> {
        let batch_sizes: Vec<usize> = inputs.iter().map(|tensor| tensor.batch_size()).collect();
        if !self.input.is::<Vec<T>>() {
            self.input = Box::new(Vec::<T>::new());
        }
        let input = self.input.downcast_mut::<Vec<T>>().expect("set just above");
        let shape = pack_inputs(&self.info.input, inputs, input)?;
        let input_tensor = T::to_tract(&shape, input)?;
        let outputs = self
            .model
            .run(tvec!(input_tensor.into()))
            .map_err(|e| e.to_string())?;
        if outputs.len() != self.info.outputs.len() {
            return Err("inference output count does not match model metadata".to_string());
        }
        let mut results: Vec<InferenceOutput> = (0..batch_sizes.len())
            .map(|_| InferenceOutput {
                tensors: Vec::new(),
            })
            .collect();
        for (output_tensor, output_info) in outputs.iter().zip(&self.info.outputs) {
            let bytes = with_element!(output_info.datatype, U => U::tract_bytes(output_tensor, &output_info.name))?;
            let slices = split_outputs(output_info, bytes, &batch_sizes)?;
            for (result, tensor) in results.iter_mut().zip(slices) {
                result.tensors.push(tensor);
            }
        }
        Ok(results)
    }
}

fn output_bytes<T: Element + Datum>(
    tensor: &tract_onnx::prelude::Tensor,
    name: &str,
) -> Result<bytes::Bytes, Error> {
    let view = tensor
        .to_plain_array_view::<T>()
        .map_err(|e| e.to_string())?;
    let data = view
        .as_slice()
        .ok_or_else(|| format!("output {name} is not contiguous"))?;
    Ok(T::write(data))
}

trait TractElement: Element {
    fn to_tract(shape: &[usize], data: &[Self]) -> Result<tract_onnx::prelude::Tensor, Error>;
    fn tract_bytes(tensor: &tract_onnx::prelude::Tensor, name: &str)
    -> Result<bytes::Bytes, Error>;
}

macro_rules! tract_element {
    ($($t:ty),*) => {
        $(impl TractElement for $t {
            fn to_tract(shape: &[usize], data: &[Self]) -> Result<tract_onnx::prelude::Tensor, Error> {
                tract_onnx::prelude::Tensor::from_shape(shape, data).map_err(|e| e.to_string())
            }

            fn tract_bytes(tensor: &tract_onnx::prelude::Tensor, name: &str) -> Result<bytes::Bytes, Error> {
                output_bytes::<$t>(tensor, name)
            }
        })*
    };
}

tract_element!(bool, u8, u16, u32, u64, i8, i16, i32, i64, f16, f32, f64);

impl TractElement for bf16 {
    fn to_tract(_shape: &[usize], _data: &[Self]) -> Result<tract_onnx::prelude::Tensor, Error> {
        Err("unsupported datatype BF16".to_string())
    }

    fn tract_bytes(
        _tensor: &tract_onnx::prelude::Tensor,
        _name: &str,
    ) -> Result<bytes::Bytes, Error> {
        Err("unsupported datatype BF16".to_string())
    }
}

impl RunBatch for TractInstance {
    fn run(&mut self, inputs: Vec<Tensor>) -> Result<Vec<InferenceOutput>, Error> {
        with_element!(self.info.input.datatype, T => self.run_typed::<T>(inputs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::RunBatch;
    use crate::tensor::tensors;

    const IMAGE: usize = 3 * 224 * 224;
    const MODEL_PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../model_repository/image_classifier/1/model.onnx"
    );

    #[test]
    fn bf16_tensors_are_refused_at_load() {
        let mut input = ModelInfo::resnet();
        input.input.datatype = DataType::Bf16;
        let mut output = ModelInfo::resnet();
        output.outputs[0].datatype = DataType::Bf16;
        for (info, name) in [(input, "image"), (output, "logits")] {
            let error = TractInstance::load("no/such/model.onnx", info)
                .err()
                .expect("BF16 must be refused");
            assert_eq!(
                error.to_string(),
                format!("{name}: unsupported datatype BF16")
            );
        }
    }

    fn fixed_image() -> Vec<f32> {
        (0..IMAGE).map(|i| (i % 257) as f32 / 128.0 - 1.0).collect()
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 0.001 + 0.001 * b.abs()
    }

    #[test]
    #[ignore = "requires the local ResNet model"]
    fn tract_backend_batches_like_single_images_and_survives_bad_input() {
        let mut instance = TractInstance::load(
            MODEL_PATH,
            crate::onnx::read_model_info(MODEL_PATH).unwrap(),
        )
        .expect("model setup failed");
        let first = vec![0.0; IMAGE];
        let second = fixed_image();
        let first_alone = instance.run(tensors(std::slice::from_ref(&first))).unwrap();
        let second_alone = instance
            .run(tensors(std::slice::from_ref(&second)))
            .unwrap();
        let together = instance.run(tensors(&[first, second.clone()])).unwrap();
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
            instance.run(tensors(&[vec![0.0; IMAGE - 1]])).is_err(),
            "short image accepted"
        );
        let again = instance.run(tensors(&[second])).unwrap();
        assert!(
            again[0].tensors[0]
                .f32s()
                .zip(second_alone[0].tensors[0].f32s())
                .all(|(a, b)| close(a, b)),
            "state poisoned"
        );

        let out = {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp");
            std::fs::create_dir_all(&dir).unwrap();
            dir
        }
        .join("logits-tract.txt");
        let text: Vec<String> = second_alone[0].tensors[0]
            .f32s()
            .map(|v| v.to_string())
            .collect();
        std::fs::write(&out, text.join("\n")).unwrap();
    }
}
