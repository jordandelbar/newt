use prost::Message;
use prost_reflect::{DescriptorPool, DynamicMessage, SerializeOptions};

use super::Settings;
use crate::{
    grpc::proto::{
        self, ModelConfig, ModelQueuePolicy, model_config::SchedulingChoice,
        model_version_policy::PolicyChoice::Latest,
    },
    model::{ModelInfo, TensorInfo},
    tensor::DataType,
};

pub(crate) fn effective_config(
    config: &ModelConfig,
    settings: &Settings,
    info: &ModelInfo,
) -> ModelConfig {
    let (backend, default_file) = match config.platform.as_str() {
        "onnxruntime_onnx" => ("onnxruntime", "model.onnx"),
        "tensorrt_plan" => ("tensorrt", "model.plan"),
        _ => (config.backend.as_str(), ""),
    };
    ModelConfig {
        name: config.name.clone(),
        platform: config.platform.clone(),
        backend: backend.to_string(),
        version_policy: Some(proto::ModelVersionPolicy {
            policy_choice: Some(Latest(proto::model_version_policy::Latest {
                num_versions: 1,
            })),
        }),
        max_batch_size: if info.batched {
            info.max_batch as i32
        } else {
            0
        },
        input: if config.input.is_empty() {
            info.inputs.iter().map(config_input).collect()
        } else {
            config.input.iter().map(listed_input).collect()
        },
        output: if config.output.is_empty() {
            info.outputs.iter().map(config_output).collect()
        } else {
            config.output.iter().map(listed_output).collect()
        },
        scheduling_choice: config_batching(settings),
        instance_group: vec![proto::ModelInstanceGroup {
            count: settings.instances as i32,
            ..Default::default()
        }],
        default_model_filename: crate::backend::model_file(config, None, default_file).to_string(),
        cc_model_filenames: config.cc_model_filenames.clone(),
        ..Default::default()
    }
}

fn config_input(tensor: &TensorInfo) -> proto::ModelInput {
    proto::ModelInput {
        name: tensor.name.clone(),
        data_type: config_data_type(tensor.datatype),
        dims: tensor.declared(false),
        ..Default::default()
    }
}

fn config_output(tensor: &TensorInfo) -> proto::ModelOutput {
    proto::ModelOutput {
        name: tensor.name.clone(),
        data_type: config_data_type(tensor.datatype),
        dims: tensor.declared(false),
        ..Default::default()
    }
}

fn listed_input(io: &proto::ModelInput) -> proto::ModelInput {
    proto::ModelInput {
        name: io.name.clone(),
        data_type: io.data_type,
        dims: io.dims.clone(),
        ..Default::default()
    }
}

fn listed_output(io: &proto::ModelOutput) -> proto::ModelOutput {
    proto::ModelOutput {
        name: io.name.clone(),
        data_type: io.data_type,
        dims: io.dims.clone(),
        ..Default::default()
    }
}

fn config_data_type(datatype: DataType) -> i32 {
    proto::DataType::from_str_name(&format!("TYPE_{}", datatype.as_str())).unwrap_or_default()
        as i32
}

fn config_batching(settings: &Settings) -> Option<SchedulingChoice> {
    let delay = settings.delay?;
    let policy = ModelQueuePolicy {
        max_queue_size: match settings.queue_capacity {
            tokio::sync::Semaphore::MAX_PERMITS => 0,
            n => n as u32,
        },
        default_timeout_microseconds: settings.timeout.map_or(0, |t| t.as_micros() as u64),
        ..Default::default()
    };
    Some(SchedulingChoice::DynamicBatching(
        proto::ModelDynamicBatching {
            max_queue_delay_microseconds: delay.as_micros() as u64,
            default_queue_policy: (policy != ModelQueuePolicy::default()).then_some(policy),
            ..Default::default()
        },
    ))
}

pub(crate) fn to_json(config: &ModelConfig) -> serde_json::Value {
    static POOL: std::sync::LazyLock<DescriptorPool> = std::sync::LazyLock::new(|| {
        DescriptorPool::decode(super::DESCRIPTOR).expect("the built-in descriptor decodes")
    });
    let schema = POOL
        .get_message_by_name("inference.ModelConfig")
        .expect("ModelConfig is in the built-in descriptor");
    let message = DynamicMessage::decode(schema, config.encode_to_vec().as_slice())
        .expect("a ModelConfig decodes as itself");
    let options = SerializeOptions::new()
        .skip_default_fields(false)
        .stringify_64_bit_integers(false)
        .use_proto_field_name(true);
    message
        .serialize_with_options(serde_json::value::Serializer, &options)
        .expect("a ModelConfig serializes to JSON")
}

#[cfg(test)]
mod tests {
    use prost_reflect::{DescriptorPool, DynamicMessage};

    use super::{effective_config, to_json};
    use crate::{
        grpc::proto::ModelConfig,
        model::{ModelInfo, TensorInfo},
        repository::Settings,
        tensor::DataType,
    };

    /// A config written as in config.pbtxt (with `:` before lists).
    fn pbtxt(text: &str) -> ModelConfig {
        let pool = DescriptorPool::decode(crate::repository::DESCRIPTOR).unwrap();
        let schema = pool.get_message_by_name("inference.ModelConfig").unwrap();
        DynamicMessage::parse_text_format(schema, text)
            .unwrap()
            .transcode_to()
            .unwrap()
    }

    fn check(file: &str, info: &ModelInfo, expected: &str) {
        let config = pbtxt(file);
        let settings = Settings::resolve(&config);
        assert_eq!(effective_config(&config, &settings, info), pbtxt(expected));
    }

    const RESNET_IO: &str = r#"
        input: [ { name: "image" data_type: TYPE_FP32 dims: [3, 224, 224] } ]
        output: [ { name: "logits" data_type: TYPE_FP32 dims: [1000] } ]
    "#;

    #[test]
    fn listed_inputs_and_outputs_without_a_scheduler_run_one_request_at_a_time() {
        check(
            &format!(
                r#"name: "resnet" platform: "onnxruntime_onnx" max_batch_size: 8 {RESNET_IO}
                instance_group: [ {{ count: 1 kind: KIND_GPU }} ]"#
            ),
            &ModelInfo::resnet(),
            &format!(
                r#"name: "resnet" platform: "onnxruntime_onnx" backend: "onnxruntime"
                version_policy {{ latest {{ num_versions: 1 }} }} default_model_filename: "model.onnx"
                max_batch_size: 8 {RESNET_IO}
                instance_group: [ {{ count: 1 }} ]"#
            ),
        );
    }

    #[test]
    fn a_minimal_config_gets_the_model_tensors_and_dynamic_batching() {
        check(
            r#"name: "m" platform: "onnxruntime_onnx" max_batch_size: 8"#,
            &ModelInfo::resnet(),
            &format!(
                r#"name: "m" platform: "onnxruntime_onnx" backend: "onnxruntime"
                version_policy {{ latest {{ num_versions: 1 }} }} default_model_filename: "model.onnx"
                max_batch_size: 8 {RESNET_IO}
                dynamic_batching {{}}
                instance_group: [ {{ count: 1 }} ]"#
            ),
        );
    }

    #[test]
    fn an_autofilled_max_batch_size_is_reported() {
        let info = ModelInfo {
            max_batch: 4,
            ..ModelInfo::resnet()
        };
        check(
            r#"name: "m" platform: "onnxruntime_onnx""#,
            &info,
            &format!(
                r#"name: "m" platform: "onnxruntime_onnx" backend: "onnxruntime"
                version_policy {{ latest {{ num_versions: 1 }} }} default_model_filename: "model.onnx"
                max_batch_size: 4 {RESNET_IO}
                dynamic_batching {{}}
                instance_group: [ {{ count: 1 }} ]"#
            ),
        );
    }

    #[test]
    fn a_model_without_batching_reports_its_full_shape() {
        let tensor = |name: &str, dims: &[i64]| {
            TensorInfo::unbatched(name.to_string(), DataType::Fp32, dims).unwrap()
        };
        let info = ModelInfo {
            batched: false,
            max_batch: 1,
            inputs: vec![tensor("x", &[-1, 4])],
            outputs: vec![tensor("y", &[-1, 2])],
        };
        let io = r#"
            input: [ { name: "x" data_type: TYPE_FP32 dims: [-1, 4] } ]
            output: [ { name: "y" data_type: TYPE_FP32 dims: [-1, 2] } ]
        "#;
        check(
            &format!(r#"name: "m" platform: "onnxruntime_onnx" max_batch_size: 0 {io}"#),
            &info,
            &format!(
                r#"name: "m" platform: "onnxruntime_onnx" backend: "onnxruntime"
                version_policy {{ latest {{ num_versions: 1 }} }} {io} default_model_filename: "model.onnx"
                instance_group: [ {{ count: 1 }} ]"#
            ),
        );
    }

    #[test]
    fn listed_tensors_show_as_written_and_unlisted_ones_come_from_the_model() {
        let tensor = |name: &str, dims: &[i64]| {
            TensorInfo::new(name.to_string(), DataType::Fp32, dims).unwrap()
        };
        // As narrowed by the listed input: [2, -1] against the model's [-1, 4].
        let info = ModelInfo {
            batched: true,
            max_batch: 8,
            inputs: vec![tensor("x", &[-1, 2, 4])],
            outputs: vec![tensor("y", &[-1, 2, 4])],
        };
        check(
            r#"name: "m" platform: "onnxruntime_onnx" max_batch_size: 8
            input: [ { name: "x" data_type: TYPE_FP32 format: FORMAT_NCHW dims: [2, -1] } ]"#,
            &info,
            r#"name: "m" platform: "onnxruntime_onnx" backend: "onnxruntime"
            version_policy { latest { num_versions: 1 } } max_batch_size: 8
            input: [ { name: "x" data_type: TYPE_FP32 dims: [2, -1] } ]
            output: [ { name: "y" data_type: TYPE_FP32 dims: [2, 4] } ]
            dynamic_batching {}
            default_model_filename: "model.onnx"
            instance_group: [ { count: 1 } ]"#,
        );
    }

    #[test]
    fn ignored_fields_are_left_out() {
        check(
            &format!(
                r#"name: "m" platform: "onnxruntime_onnx" max_batch_size: 8 {RESNET_IO}
                optimization {{ priority: PRIORITY_MAX }}
                instance_group: [ {{ count: 2 }}, {{ count: 1 kind: KIND_CPU }} ]"#
            ),
            &ModelInfo::resnet(),
            &format!(
                r#"name: "m" platform: "onnxruntime_onnx" backend: "onnxruntime"
                version_policy {{ latest {{ num_versions: 1 }} }} default_model_filename: "model.onnx"
                max_batch_size: 8 {RESNET_IO}
                instance_group: [ {{ count: 2 }} ]"#
            ),
        );
    }

    #[test]
    fn dynamic_batching_keeps_the_supported_fields() {
        check(
            &format!(
                r#"name: "m" platform: "onnxruntime_onnx" max_batch_size: 8 {RESNET_IO}
                dynamic_batching {{
                  max_queue_delay_microseconds: 100
                  preferred_batch_size: [4]
                  default_queue_policy {{ max_queue_size: 4 default_timeout_microseconds: 50 }}
                }}"#
            ),
            &ModelInfo::resnet(),
            &format!(
                r#"name: "m" platform: "onnxruntime_onnx" backend: "onnxruntime"
                version_policy {{ latest {{ num_versions: 1 }} }} default_model_filename: "model.onnx"
                max_batch_size: 8 {RESNET_IO}
                dynamic_batching {{
                  max_queue_delay_microseconds: 100
                  default_queue_policy {{ max_queue_size: 4 default_timeout_microseconds: 50 }}
                }}
                instance_group: [ {{ count: 1 }} ]"#
            ),
        );
    }

    #[test]
    fn a_queue_policy_without_limits_is_left_out() {
        check(
            &format!(
                r#"name: "m" platform: "onnxruntime_onnx" max_batch_size: 8 {RESNET_IO}
                dynamic_batching {{
                  max_queue_delay_microseconds: 100
                  default_queue_policy {{ max_queue_size: 0 default_timeout_microseconds: 0 }}
                }}"#
            ),
            &ModelInfo::resnet(),
            &format!(
                r#"name: "m" platform: "onnxruntime_onnx" backend: "onnxruntime"
                version_policy {{ latest {{ num_versions: 1 }} }} default_model_filename: "model.onnx"
                max_batch_size: 8 {RESNET_IO}
                dynamic_batching {{ max_queue_delay_microseconds: 100 }}
                instance_group: [ {{ count: 1 }} ]"#
            ),
        );
    }

    #[test]
    fn tensorrt_keeps_its_model_files_and_batches_dynamically() {
        check(
            &format!(
                r#"name: "m" backend: "tensorrt" platform: "tensorrt_plan" max_batch_size: 8
                {RESNET_IO}
                default_model_filename: "b.plan"
                cc_model_filenames {{ key: "7.5" value: "a.plan" }}"#
            ),
            &ModelInfo::resnet(),
            &format!(
                r#"name: "m" platform: "tensorrt_plan" backend: "tensorrt"
                version_policy {{ latest {{ num_versions: 1 }} }}
                max_batch_size: 8 {RESNET_IO}
                dynamic_batching {{}}
                instance_group: [ {{ count: 1 }} ]
                default_model_filename: "b.plan"
                cc_model_filenames {{ key: "7.5" value: "a.plan" }}"#
            ),
        );
    }

    /// The fields newt reports print as Triton prints them (`triton/resnet.json` in
    /// newt-plans/config-endpoint, Triton 25.10).
    #[test]
    fn json_matches_tritons_format() {
        let file = pbtxt(&format!(
            r#"name: "resnet" platform: "onnxruntime_onnx" max_batch_size: 8 {RESNET_IO}"#
        ));
        let config = effective_config(&file, &Settings::resolve(&file), &ModelInfo::resnet());
        let json = to_json(&config);

        let triton = serde_json::json!({
            "name": "resnet", "platform": "onnxruntime_onnx", "backend": "onnxruntime",
            "max_batch_size": 8,
            "input": [{"name": "image", "data_type": "TYPE_FP32", "format": "FORMAT_NONE",
                "dims": [3, 224, 224], "is_shape_tensor": false, "allow_ragged_batch": false,
                "optional": false, "is_non_linear_format_io": false}],
            "output": [{"name": "logits", "data_type": "TYPE_FP32", "dims": [1000],
                "label_filename": "", "is_shape_tensor": false,
                "is_non_linear_format_io": false}],
            "version_policy": {"latest": {"num_versions": 1}},
        });
        for (key, value) in triton.as_object().unwrap() {
            assert_eq!(&json[key], value, "{key}");
        }
        assert!(
            json.get("dynamic_batching").is_none(),
            "no scheduler, none printed"
        );
    }
}
