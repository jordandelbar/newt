use crate::engine::Error;
use crate::model::{ModelInfo, TensorInfo};
use prost::Message;

mod pb {
    tonic::include_proto!("onnx");
}

pub fn read_model_info(path: &str) -> Result<ModelInfo, Error> {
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
        .map(tensor_info)
        .collect::<Result<Vec<_>, _>>()?;
    let outputs = graph
        .output
        .iter()
        .map(tensor_info)
        .collect::<Result<Vec<_>, _>>()?;
    ModelInfo::from_lists(inputs, outputs)
}

fn tensor_info(value: &pb::ValueInfoProto) -> Result<TensorInfo, Error> {
    let name = value.name.clone().unwrap_or_default();
    let Some(pb::type_proto::Value::TensorType(tensor)) =
        value.r#type.as_ref().and_then(|t| t.value.as_ref())
    else {
        return Err(format!("{name}: not a tensor"));
    };
    if tensor.elem_type != Some(pb::tensor_proto::DataType::Float as i32) {
        return Err(format!("{name}: only FP32 tensors are supported"));
    }
    let dims = &tensor
        .shape
        .as_ref()
        .ok_or_else(|| format!("{name}: no shape"))?
        .dim;
    let shape = dims
        .iter()
        .map(|d| match &d.value {
            Some(pb::tensor_shape_proto::dimension::Value::DimValue(n)) => *n,
            _ => -1,
        })
        .collect();
    Ok(TensorInfo {
        name,
        datatype: crate::tensor::DataType::Fp32,
        shape,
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
        let info = read_model_info(MODEL_PATH).expect("model setup failed");
        let tensor = |name: &str, shape: &[i64]| TensorInfo {
            name: name.to_string(),
            datatype: crate::tensor::DataType::Fp32,
            shape: shape.to_vec(),
        };
        assert_eq!(info.input, tensor("image", &[-1, 3, 224, 224]));
        assert_eq!(info.outputs[0], tensor("logits", &[-1, 1000]));
        assert_eq!(info.outputs[0].item_shape(), vec![1, 1000]);
        assert_eq!(info.input.item_len(), 3 * 224 * 224);
    }

    #[test]
    fn fails_on_a_missing_file() {
        assert!(read_model_info("/nonexistent/model.onnx").is_err());
    }
}
