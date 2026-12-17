use std::time::Duration;

use crate::{
    engine::{InferenceOutput, Job, JobQueue},
    grpc::proto::ModelConfig,
    model::{Model, ModelInfo, TensorInfo},
    repository::Settings,
    tensor::{DataType, Tensor},
};

pub(crate) enum Load {
    Loading,
    Loaded(ModelInfo),
    Failed(&'static str),
}

impl Model {
    /// Dropping the returned receiver closes the queue, as a dead pipeline would.
    pub(crate) fn stub(name: &str, load: Load) -> (Model, tokio::sync::mpsc::Receiver<Job>) {
        let (queue, jobs) = JobQueue::new(100);
        let info = match load {
            Load::Loading => std::sync::OnceLock::new(),
            Load::Loaded(info) => std::sync::OnceLock::from(Ok(info)),
            Load::Failed(reason) => std::sync::OnceLock::from(Err(reason.to_string())),
        };
        let config = ModelConfig {
            name: name.to_string(),
            platform: "onnxruntime_onnx".to_string(),
            ..Default::default()
        };
        let model = Model {
            name: name.to_string(),
            queue,
            info: std::sync::Arc::new(info),
            version: 1,
            platform: "onnxruntime_onnx".to_string(),
            settings: Settings {
                queue_capacity: 100,
                timeout: Some(Duration::from_millis(500)),
                ..Settings::resolve(&config)
            },
            config: std::sync::Arc::new(config),
        };
        (model, jobs)
    }
}

/// What a fake pipeline does with the jobs a `Model::stub` queues.
pub(crate) enum Worker {
    IsGone,
    IsBusy,
    Fails(&'static str),
    DropsTheReply,
    Stalls,
}

impl Worker {
    pub(crate) fn start(
        self,
        model: &Model,
        mut jobs: tokio::sync::mpsc::Receiver<Job>,
    ) -> tokio::task::JoinHandle<()> {
        match self {
            Worker::IsGone => {
                drop(jobs);
                tokio::spawn(async {})
            }
            Worker::IsBusy => {
                while model.queue.send(parked_job()).is_ok() {}
                tokio::spawn(async move {
                    let _jobs = jobs;
                    std::future::pending::<()>().await;
                })
            }
            Worker::Fails(reason) => tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                job.reply.send(Err(reason.to_string())).unwrap();
            }),
            Worker::DropsTheReply => tokio::spawn(async move {
                drop(jobs.recv().await.unwrap());
            }),
            Worker::Stalls => tokio::spawn(async move {
                let _job = jobs.recv().await.unwrap();
                std::future::pending::<()>().await;
            }),
        }
    }
}

fn parked_job() -> Job {
    let (reply, _) = tokio::sync::oneshot::channel();
    let now = std::time::Instant::now();
    Job {
        reply,
        tensors: vec![crate::tensor::Tensor::from_f32(&[], vec![1, 0])],
        batch_size: 1,
        deadline: Some(now + std::time::Duration::from_secs(30)),
        admission_timestamp: now,
        request_span: tracing::Span::none(),
        phase: tracing::Span::none(),
        permit: None,
    }
}

#[cfg(any(feature = "ort", feature = "tract"))]
pub(crate) fn batched_config(max_batch_size: i32) -> ModelConfig {
    ModelConfig {
        max_batch_size,
        ..Default::default()
    }
}

impl ModelInfo {
    pub(crate) fn resnet() -> Self {
        let tensor = |name: &str, shape: &[i64]| {
            TensorInfo::new(name.to_string(), DataType::Fp32, shape).unwrap()
        };
        ModelInfo {
            batched: true,
            max_batch: 8,
            inputs: vec![tensor("image", &[-1, 3, 224, 224])],
            outputs: vec![tensor("logits", &[-1, 1000])],
        }
    }

    /// ResNet-18 with three outputs, in this config order: logits, probs, embedding.
    pub(crate) fn resnet_multi() -> Self {
        let tensor = |name: &str, shape: &[i64]| {
            TensorInfo::new(name.to_string(), DataType::Fp32, shape).unwrap()
        };
        ModelInfo {
            batched: true,
            max_batch: 8,
            inputs: vec![tensor("image", &[-1, 3, 224, 224])],
            outputs: vec![
                tensor("logits", &[-1, 1000]),
                tensor("probs", &[-1, 1000]),
                tensor("embedding", &[-1, 512]),
            ],
        }
    }

    pub(crate) fn two_inputs() -> Self {
        let tensor = |name: &str, datatype: DataType, shape: &[i64]| {
            TensorInfo::new(name.to_string(), datatype, shape).unwrap()
        };
        ModelInfo {
            batched: true,
            max_batch: 8,
            inputs: vec![
                tensor("ids", DataType::Int64, &[-1, 4]),
                tensor("scale", DataType::Fp32, &[-1, 1]),
            ],
            outputs: vec![tensor("y", DataType::Fp32, &[-1, 4])],
        }
    }

    pub(crate) fn mnist() -> Self {
        let tensor = |name: &str, shape: &[i64]| {
            TensorInfo::new(name.to_string(), DataType::Fp32, shape).unwrap()
        };
        ModelInfo {
            batched: true,
            max_batch: 8,
            inputs: vec![tensor("pixels", &[-1, 784])],
            outputs: vec![tensor("probs", &[-1, 10])],
        }
    }
}

#[cfg(test)]
impl InferenceOutput {
    /// Test helper: one FP32 output per list, each shaped `[1, len]`.
    pub(crate) fn from_f32s(outputs: Vec<Vec<f32>>) -> Self {
        Self {
            tensors: outputs
                .iter()
                .map(|values| Tensor::from_f32(values, vec![1, values.len()]))
                .collect(),
        }
    }
}

/// Test helper: one `Tensor` per image, for building batches from float literals.
#[cfg(any(feature = "ort", feature = "tract"))]
pub(crate) fn tensors(images: &[Vec<f32>]) -> Vec<crate::tensor::Tensor> {
    images
        .iter()
        .map(|image| crate::tensor::Tensor::from_f32(image, vec![1, image.len()]))
        .collect()
}

#[cfg(any(feature = "ort", feature = "tract"))]
pub(crate) fn resnet_tensors(images: &[Vec<f32>]) -> Vec<crate::tensor::Tensor> {
    images
        .iter()
        .map(|image| crate::tensor::Tensor::from_f32(image, vec![1, 3, 224, 224]))
        .collect()
}
