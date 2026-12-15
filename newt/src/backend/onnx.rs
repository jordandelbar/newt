use crate::engine::Error;
use crate::grpc::proto::ModelConfig;
use crate::model::{AUTOFILLED_MAX_BATCH, DeclaredTensor, ModelInfo};
use crate::tensor::DataType;
use pb::tensor_proto::DataType as Onnx;
use prost::Message;

mod pb {
    tonic::include_proto!("onnx");
}

pub fn read_model_info(path: &str, config: &ModelConfig) -> Result<ModelInfo, Error> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let model = pb::ModelProto::decode(bytes.as_slice()).map_err(|e| e.to_string())?;
    let graph = model.graph.ok_or("model has no graph")?;
    let weights: std::collections::HashSet<&str> = graph
        .initializer
        .iter()
        .filter_map(|t| t.name.as_deref())
        .collect();
    let inputs = graph
        .input
        .iter()
        .filter(|v| !weights.contains(v.name.as_deref().unwrap_or("")))
        .map(declared)
        .collect::<Result<Vec<_>, _>>()?;
    let outputs = graph
        .output
        .iter()
        .map(declared)
        .collect::<Result<Vec<_>, _>>()?;
    ModelInfo::from_model(inputs, outputs, config, AUTOFILLED_MAX_BATCH)
}

fn datatype(elem_type: Option<i32>) -> Result<DataType, Error> {
    let onnx = elem_type
        .and_then(|n| Onnx::try_from(n).ok())
        .ok_or("unknown datatype")?;
    Ok(match onnx {
        Onnx::Bool => DataType::Bool,
        Onnx::Uint8 => DataType::Uint8,
        Onnx::Uint16 => DataType::Uint16,
        Onnx::Uint32 => DataType::Uint32,
        Onnx::Uint64 => DataType::Uint64,
        Onnx::Int8 => DataType::Int8,
        Onnx::Int16 => DataType::Int16,
        Onnx::Int32 => DataType::Int32,
        Onnx::Int64 => DataType::Int64,
        Onnx::Float16 => DataType::Fp16,
        Onnx::Float => DataType::Fp32,
        Onnx::Double => DataType::Fp64,
        Onnx::Bfloat16 => DataType::Bf16,
        other => return Err(format!("unsupported datatype {}", other.as_str_name())),
    })
}

fn declared(value: &pb::ValueInfoProto) -> Result<DeclaredTensor, Error> {
    let name = value.name.clone().unwrap_or_default();
    let Some(pb::type_proto::Value::TensorType(tensor)) =
        value.r#type.as_ref().and_then(|t| t.value.as_ref())
    else {
        return Err(format!("{name}: not a tensor"));
    };
    let datatype = datatype(tensor.elem_type).map_err(|e| format!("{name}: {e}"))?;
    let dims = &tensor
        .shape
        .as_ref()
        .ok_or_else(|| format!("{name}: no shape"))?
        .dim;
    let dims: Vec<i64> = dims
        .iter()
        .map(|d| match &d.value {
            Some(pb::tensor_shape_proto::dimension::Value::DimValue(n)) => *n,
            _ => -1,
        })
        .collect();
    Ok(DeclaredTensor {
        name,
        datatype,
        dims,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::TensorInfo;

    const MODEL_PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../model_repository/image_classifier/1/model.onnx"
    );

    #[test]
    #[ignore = "requires the local ResNet model"]
    fn reads_the_signature_from_the_file() {
        let info = read_model_info(MODEL_PATH, &crate::test_util::batched_config(8))
            .expect("model setup failed");
        let tensor = |name: &str, shape: &[i64]| {
            TensorInfo::new(name.to_string(), crate::tensor::DataType::Fp32, shape).unwrap()
        };
        assert_eq!(info.inputs[0], tensor("image", &[-1, 3, 224, 224]));
        assert_eq!(info.outputs[0], tensor("logits", &[-1, 1000]));
        assert_eq!(info.outputs[0].declared(true), vec![-1, 1000]);
        assert_eq!(
            info.inputs[0].item,
            vec![
                crate::tensor::Dim::Fixed(3),
                crate::tensor::Dim::Fixed(224),
                crate::tensor::Dim::Fixed(224)
            ]
        );
    }

    #[test]
    fn maps_supported_onnx_types() {
        let cases = [
            (Onnx::Bool, DataType::Bool),
            (Onnx::Uint8, DataType::Uint8),
            (Onnx::Uint16, DataType::Uint16),
            (Onnx::Uint32, DataType::Uint32),
            (Onnx::Uint64, DataType::Uint64),
            (Onnx::Int8, DataType::Int8),
            (Onnx::Int16, DataType::Int16),
            (Onnx::Int32, DataType::Int32),
            (Onnx::Int64, DataType::Int64),
            (Onnx::Float16, DataType::Fp16),
            (Onnx::Float, DataType::Fp32),
            (Onnx::Double, DataType::Fp64),
            (Onnx::Bfloat16, DataType::Bf16),
        ];
        for (onnx, expected) in cases {
            assert_eq!(datatype(Some(onnx as i32)), Ok(expected), "{onnx:?}");
        }
    }

    #[test]
    fn refuses_unsupported_types_by_onnx_name() {
        for onnx in [Onnx::String, Onnx::Complex64, Onnx::Float8e4m3fn] {
            let expected = format!("unsupported datatype {}", onnx.as_str_name());
            assert_eq!(datatype(Some(onnx as i32)), Err(expected));
        }
    }

    #[test]
    fn refuses_missing_or_undefined_types() {
        assert_eq!(datatype(None), Err("unknown datatype".to_string()));
        assert_eq!(datatype(Some(9999)), Err("unknown datatype".to_string()));
    }

    #[test]
    fn fails_on_a_missing_file() {
        assert!(
            read_model_info(
                "/nonexistent/model.onnx",
                &crate::test_util::batched_config(8)
            )
            .is_err()
        );
    }
}
