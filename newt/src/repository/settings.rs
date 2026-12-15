use std::time::Duration;

use crate::grpc::proto::{ModelConfig, ModelQueuePolicy, model_config::SchedulingChoice};

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Settings {
    pub(crate) delay: Option<Duration>,
    pub(crate) queue_capacity: usize,
    pub(crate) timeout: Option<Duration>,
    pub(crate) instances: usize,
}

impl Settings {
    pub(crate) fn resolve(config: &ModelConfig) -> Self {
        Self {
            delay: batching_delay(config),
            queue_capacity: queue_capacity(config),
            timeout: request_timeout(config),
            instances: config.instance_group.first().map_or(1, |g| g.count.max(1)) as usize,
        }
    }
}

fn queue_policy(config: &ModelConfig) -> ModelQueuePolicy {
    match &config.scheduling_choice {
        Some(SchedulingChoice::DynamicBatching(d)) => d.default_queue_policy.unwrap_or_default(),
        _ => ModelQueuePolicy::default(),
    }
}

fn batching_delay(config: &ModelConfig) -> Option<Duration> {
    match &config.scheduling_choice {
        Some(SchedulingChoice::DynamicBatching(d)) => {
            Some(Duration::from_micros(d.max_queue_delay_microseconds))
        }
        _ => match config.platform.as_str() {
            "tensorrt_plan" => Some(Duration::ZERO),
            "onnxruntime_onnx" if config.input.is_empty() || config.output.is_empty() => {
                Some(Duration::ZERO)
            }
            _ => None,
        },
    }
}

fn queue_capacity(config: &ModelConfig) -> usize {
    match queue_policy(config).max_queue_size {
        0 => tokio::sync::Semaphore::MAX_PERMITS,
        n => n as usize,
    }
}

fn request_timeout(config: &ModelConfig) -> Option<Duration> {
    match queue_policy(config).default_timeout_microseconds {
        0 => None,
        us => Some(Duration::from_micros(us)),
    }
}

#[cfg(test)]
mod tests {
    mod batching_delay {
        use std::time::Duration;

        use super::super::batching_delay;
        use crate::grpc::proto::model_config::SchedulingChoice;
        use crate::grpc::proto::{ModelConfig, ModelDynamicBatching, ModelInput, ModelOutput};
        use rstest::rstest;

        const ONNX: &str = "onnxruntime_onnx";
        const TENSORRT: &str = "tensorrt_plan";

        fn config(platform: &str, inputs: usize, outputs: usize) -> ModelConfig {
            ModelConfig {
                platform: platform.to_string(),
                max_batch_size: 8,
                input: vec![ModelInput::default(); inputs],
                output: vec![ModelOutput::default(); outputs],
                ..Default::default()
            }
        }

        #[rstest]
        #[case::onnx_lists_nothing(config(ONNX, 0, 0), Some(Duration::ZERO))]
        #[case::onnx_lists_inputs_only(config(ONNX, 1, 0), Some(Duration::ZERO))]
        #[case::onnx_lists_inputs_and_outputs(config(ONNX, 1, 1), None)]
        #[case::tensorrt_lists_inputs_and_outputs(config(TENSORRT, 1, 1), Some(Duration::ZERO))]
        #[case::another_platform(config("ensemble", 0, 0), None)]
        fn without_a_scheduler_follows_what_triton_fills_in(
            #[case] config: ModelConfig,
            #[case] expected: Option<Duration>,
        ) {
            assert_eq!(batching_delay(&config), expected);
        }

        #[rstest]
        fn dynamic_batching_sets_the_delay_on_any_platform(
            #[values(ONNX, TENSORRT, "ensemble")] platform: &str,
        ) {
            let config = ModelConfig {
                scheduling_choice: Some(SchedulingChoice::DynamicBatching(ModelDynamicBatching {
                    max_queue_delay_microseconds: 2000,
                    ..Default::default()
                })),
                ..config(platform, 1, 1)
            };

            assert_eq!(batching_delay(&config), Some(Duration::from_micros(2000)));
        }
    }

    mod queue_capacity {
        use super::super::queue_capacity;
        use crate::grpc::proto::model_config::SchedulingChoice;
        use crate::grpc::proto::{ModelConfig, ModelDynamicBatching, ModelQueuePolicy};
        use rstest::rstest;
        use tokio::sync::Semaphore;

        fn batching(policy: Option<ModelQueuePolicy>) -> Option<SchedulingChoice> {
            Some(SchedulingChoice::DynamicBatching(ModelDynamicBatching {
                default_queue_policy: policy,
                ..Default::default()
            }))
        }

        fn policy(
            max_queue_size: u32,
            default_timeout_microseconds: u64,
        ) -> Option<ModelQueuePolicy> {
            Some(ModelQueuePolicy {
                max_queue_size,
                default_timeout_microseconds,
                ..Default::default()
            })
        }

        #[rstest]
        #[case::no_dynamic_batching(None, Semaphore::MAX_PERMITS)]
        #[case::no_queue_policy(batching(None), Semaphore::MAX_PERMITS)]
        #[case::explicit_zero(batching(policy(0, 0)), Semaphore::MAX_PERMITS)]
        #[case::only_a_timeout(batching(policy(0, 1000)), Semaphore::MAX_PERMITS)]
        #[case::configured(batching(policy(50, 0)), 50)]
        fn follows_max_queue_size_with_zero_as_unlimited(
            #[case] scheduling_choice: Option<SchedulingChoice>,
            #[case] expected: usize,
        ) {
            let config = ModelConfig {
                scheduling_choice,
                ..Default::default()
            };

            assert_eq!(queue_capacity(&config), expected);
            // The capacity must be one tokio accepts, or the model panics on load.
            drop(tokio::sync::mpsc::channel::<()>(expected));
        }
    }

    mod request_timeout {
        use super::super::request_timeout;
        use crate::grpc::proto::model_config::SchedulingChoice;
        use crate::grpc::proto::{ModelConfig, ModelDynamicBatching, ModelQueuePolicy};
        use rstest::rstest;
        use std::time::Duration;

        fn timeout_us(default_timeout_microseconds: Option<u64>) -> Option<SchedulingChoice> {
            Some(SchedulingChoice::DynamicBatching(ModelDynamicBatching {
                default_queue_policy: default_timeout_microseconds.map(|us| ModelQueuePolicy {
                    default_timeout_microseconds: us,
                    ..Default::default()
                }),
                ..Default::default()
            }))
        }

        #[rstest]
        #[case::no_dynamic_batching(None, None)]
        #[case::no_queue_policy(timeout_us(None), None)]
        #[case::explicit_zero(timeout_us(Some(0)), None)]
        #[case::configured(timeout_us(Some(1000)), Some(Duration::from_millis(1)))]
        fn follows_default_timeout_with_zero_as_none(
            #[case] scheduling_choice: Option<SchedulingChoice>,
            #[case] expected: Option<Duration>,
        ) {
            let config = ModelConfig {
                scheduling_choice,
                ..Default::default()
            };

            assert_eq!(request_timeout(&config), expected);
        }
    }
}
