use std::time::Duration;

use crate::engine::{Error, InferError, Job, batcher, gpu_worker};
use crate::grpc::proto::{ModelConfig, ModelQueuePolicy, model_config::SchedulingChoice};
use crate::repository::ModelEntry;
use crate::tensor::DataType;

pub struct Pipeline {
    batcher: std::thread::JoinHandle<()>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl Pipeline {
    pub async fn join(self) {
        let threads = std::iter::once(self.batcher).chain(self.workers);
        let _ = tokio::task::spawn_blocking(move || {
            for worker in threads {
                let _ = worker.join();
            }
        })
        .await;
    }
}

#[derive(Clone)]
pub struct Model {
    pub name: String,
    pub job_tx: tokio::sync::mpsc::Sender<Job>,
    pub info: std::sync::Arc<std::sync::OnceLock<Result<ModelInfo, String>>>,
    pub version: u64,
    pub platform: String,
    pub max_batch: usize,
    pub timeout: Option<Duration>,
}

impl Model {
    pub(crate) fn ready_info(&self) -> Result<&ModelInfo, InferError> {
        match self.info.get() {
            Some(Ok(info)) => Ok(info),
            Some(Err(reason)) => Err(InferError::ModelFailed {
                name: self.name.clone(),
                reason: reason.clone(),
            }),
            None => Err(InferError::ModelNotReady(self.name.clone())),
        }
    }

    pub fn start(entry: ModelEntry) -> (Model, Pipeline) {
        let config = &entry.config;
        let max_batch = config.max_batch_size.max(1) as usize;
        let delay = match &config.scheduling_choice {
            Some(SchedulingChoice::DynamicBatching(d)) => {
                std::time::Duration::from_micros(d.max_queue_delay_microseconds)
            }
            _ => std::time::Duration::ZERO,
        };
        let instances = config.instance_group.first().map_or(1, |g| g.count.max(1)) as usize;

        let (job_tx, job_rx) = tokio::sync::mpsc::channel(queue_capacity(config));
        let (batch_tx, batch_rx) = tokio::sync::mpsc::channel(1);
        let (ready_tx, ready_rx) = tokio::sync::mpsc::channel::<()>(1);
        let batcher =
            std::thread::spawn(move || batcher(job_rx, ready_rx, batch_tx, delay, max_batch));
        let timeout = request_timeout(config);

        let model = Model {
            name: config.name.clone(),
            job_tx,
            info: std::sync::Arc::new(std::sync::OnceLock::new()),
            version: entry.version,
            platform: config.platform.clone(),
            max_batch,
            timeout,
        };
        let batch_rx = std::sync::Arc::new(std::sync::Mutex::new(batch_rx));
        let entry = std::sync::Arc::new(entry);
        let workers = (0..instances)
            .map(|_| {
                let batch_rx = batch_rx.clone();
                let ready_tx = ready_tx.clone();
                let info = model.info.clone();
                let entry = entry.clone();
                std::thread::spawn(move || match crate::backend::load_instance(&entry) {
                    Ok((instance, model_info)) => {
                        let _ = info.set(Ok(model_info));
                        gpu_worker(batch_rx, ready_tx, instance)
                    }
                    Err(error) => {
                        let _ = info.set(Err(error));
                    }
                })
            })
            .collect();
        (model, Pipeline { batcher, workers })
    }
}

fn queue_policy(config: &ModelConfig) -> ModelQueuePolicy {
    match &config.scheduling_choice {
        Some(SchedulingChoice::DynamicBatching(d)) => d.default_queue_policy.unwrap_or_default(),
        _ => ModelQueuePolicy::default(),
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

#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub datatype: DataType,
    pub shape: Vec<i64>,
}

impl TensorInfo {
    pub fn item_shape(&self) -> Vec<i64> {
        let mut shape = self.shape.clone();
        shape[0] = 1;
        shape
    }

    pub fn item_len(&self) -> usize {
        self.shape[1..].iter().product::<i64>() as usize
    }

    fn check_batched(&self) -> Result<(), Error> {
        match self.shape.split_first() {
            Some((&-1, rest)) if !rest.is_empty() && rest.iter().all(|&d| d > 0) => Ok(()),
            _ => Err(format!(
                "{}: expected a dynamic batch then fixed dimensions [-1, ...], got {:?}",
                self.name, self.shape
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
}

impl ModelInfo {
    pub fn from_lists(inputs: Vec<TensorInfo>, outputs: Vec<TensorInfo>) -> Result<Self, Error> {
        if inputs.is_empty() {
            return Err("this server requires at least one input".to_string());
        }
        if outputs.is_empty() {
            return Err("this server requires at least one output".to_string());
        }
        for tensor in inputs.iter().chain(&outputs) {
            tensor.check_batched()?;
        }
        Ok(Self { inputs, outputs })
    }
}

#[cfg(test)]
impl Pipeline {
    /// Nothing to drain.
    pub(crate) fn stub() -> Pipeline {
        Pipeline {
            batcher: std::thread::spawn(|| {}),
            workers: Vec::new(),
        }
    }
}

#[cfg(test)]
pub(crate) enum Load {
    Loading,
    Loaded(ModelInfo),
    Failed(&'static str),
}

#[cfg(test)]
impl Model {
    /// Dropping the returned receiver closes the queue, as a dead pipeline would.
    pub(crate) fn stub(name: &str, load: Load) -> (Model, tokio::sync::mpsc::Receiver<Job>) {
        let (job_tx, jobs) = tokio::sync::mpsc::channel(100);
        let info = match load {
            Load::Loading => std::sync::OnceLock::new(),
            Load::Loaded(info) => std::sync::OnceLock::from(Ok(info)),
            Load::Failed(reason) => std::sync::OnceLock::from(Err(reason.to_string())),
        };
        let model = Model {
            name: name.to_string(),
            job_tx,
            info: std::sync::Arc::new(info),
            version: 1,
            platform: "onnxruntime_onnx".to_string(),
            max_batch: 8,
            timeout: Some(Duration::from_millis(500)),
        };
        (model, jobs)
    }
}

/// What a fake pipeline does with the jobs a `Model::stub` queues.
#[cfg(test)]
pub(crate) enum Worker {
    IsGone,
    IsBusy,
    Fails(&'static str),
    DropsTheReply,
    Stalls,
}

#[cfg(test)]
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
                while model.job_tx.try_send(parked_job()).is_ok() {}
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

#[cfg(test)]
fn parked_job() -> Job {
    let (reply, _) = tokio::sync::oneshot::channel();
    let now = std::time::Instant::now();
    Job {
        reply,
        tensors: vec![crate::tensor::Tensor::from_f32(&[], vec![1, 0])],
        batch_size: 1,
        deadline: Some(now + std::time::Duration::from_secs(30)),
        admission_timestamp: now,
        request: tracing::Span::none(),
        phase: tracing::Span::none(),
    }
}

#[cfg(test)]
impl ModelInfo {
    pub(crate) fn resnet() -> Self {
        let tensor = |name: &str, shape: &[i64]| TensorInfo {
            name: name.to_string(),
            datatype: DataType::Fp32,
            shape: shape.to_vec(),
        };
        ModelInfo {
            inputs: vec![tensor("image", &[-1, 3, 224, 224])],
            outputs: vec![tensor("logits", &[-1, 1000])],
        }
    }

    /// ResNet-18 with three outputs, in this config order: logits, probs, embedding.
    pub(crate) fn resnet_multi() -> Self {
        let tensor = |name: &str, shape: &[i64]| TensorInfo {
            name: name.to_string(),
            datatype: DataType::Fp32,
            shape: shape.to_vec(),
        };
        ModelInfo {
            inputs: vec![tensor("image", &[-1, 3, 224, 224])],
            outputs: vec![
                tensor("logits", &[-1, 1000]),
                tensor("probs", &[-1, 1000]),
                tensor("embedding", &[-1, 512]),
            ],
        }
    }

    pub(crate) fn two_inputs() -> Self {
        let tensor = |name: &str, datatype: DataType, shape: &[i64]| TensorInfo {
            name: name.to_string(),
            datatype,
            shape: shape.to_vec(),
        };
        ModelInfo {
            inputs: vec![
                tensor("ids", DataType::Int64, &[-1, 4]),
                tensor("scale", DataType::Fp32, &[-1, 1]),
            ],
            outputs: vec![tensor("y", DataType::Fp32, &[-1, 4])],
        }
    }

    pub(crate) fn mnist() -> Self {
        let tensor = |name: &str, shape: &[i64]| TensorInfo {
            name: name.to_string(),
            datatype: DataType::Fp32,
            shape: shape.to_vec(),
        };
        ModelInfo {
            inputs: vec![tensor("pixels", &[-1, 784])],
            outputs: vec![tensor("probs", &[-1, 10])],
        }
    }
}

#[cfg(test)]
mod tests {
    mod from_lists {
        use crate::model::{ModelInfo, TensorInfo};
        use crate::tensor::DataType;
        use rstest::rstest;

        fn tensor(name: &str, shape: &[i64]) -> TensorInfo {
            TensorInfo {
                name: name.to_string(),
                datatype: DataType::Fp32,
                shape: shape.to_vec(),
            }
        }

        #[test]
        fn keeps_the_one_batched_input_and_output() {
            let (input, output) = (tensor("image", &[-1, 4]), tensor("logits", &[-1, 2]));

            let info = ModelInfo::from_lists(vec![input.clone()], vec![output.clone()]);

            assert_eq!(
                info.unwrap(),
                ModelInfo {
                    inputs: vec![input],
                    outputs: vec![output]
                }
            );
        }

        #[test]
        fn keeps_multiple_outputs_in_order() {
            let input = tensor("image", &[-1, 3, 224, 224]);
            let outputs = vec![
                tensor("boxes", &[-1, 100, 4]),
                tensor("scores", &[-1, 100, 80]),
            ];

            let info = ModelInfo::from_lists(vec![input.clone()], outputs.clone()).unwrap();

            assert_eq!(
                info,
                ModelInfo {
                    inputs: vec![input],
                    outputs
                }
            );
        }

        #[test]
        fn keeps_multiple_inputs_in_order() {
            let inputs = vec![tensor("ids", &[-1, 128]), tensor("mask", &[-1, 128])];
            let outputs = vec![tensor("logits", &[-1, 2])];

            let info = ModelInfo::from_lists(inputs.clone(), outputs.clone()).unwrap();

            assert_eq!(info, ModelInfo { inputs, outputs });
        }

        #[test]
        fn rejects_no_outputs() {
            let info = ModelInfo::from_lists(vec![tensor("image", &[-1, 4])], vec![]);

            assert_eq!(
                info.unwrap_err(),
                "this server requires at least one output"
            );
        }

        #[test]
        fn validates_later_outputs() {
            let info = ModelInfo::from_lists(
                vec![tensor("image", &[-1, 4])],
                vec![
                    tensor("boxes", &[-1, 100, 4]),
                    tensor("scores", &[1, 100, 80]),
                ],
            );

            assert_eq!(
                info.unwrap_err(),
                "scores: expected a dynamic batch then fixed dimensions [-1, ...], got [1, 100, 80]"
            );
        }

        #[rstest]
        #[case::no_input(
            vec![],
            vec![tensor("logits", &[-1, 2])],
            "this server requires at least one input"
        )]
        #[case::later_input_with_a_fixed_batch(
            vec![tensor("image", &[-1, 4]), tensor("mask", &[1, 4])],
            vec![tensor("logits", &[-1, 2])],
            "mask: expected a dynamic batch then fixed dimensions [-1, ...], got [1, 4]"
        )]
        #[case::fixed_batch(
            vec![tensor("image", &[1, 4])],
            vec![tensor("logits", &[-1, 2])],
            "image: expected a dynamic batch then fixed dimensions [-1, ...], got [1, 4]"
        )]
        #[case::no_item_dims(
            vec![tensor("image", &[-1])],
            vec![tensor("logits", &[-1, 2])],
            "image: expected a dynamic batch then fixed dimensions [-1, ...], got [-1]"
        )]
        #[case::dynamic_item_dim(
            vec![tensor("image", &[-1, -1])],
            vec![tensor("logits", &[-1, 2])],
            "image: expected a dynamic batch then fixed dimensions [-1, ...], got [-1, -1]"
        )]
        fn rejects_a_signature_this_server_cannot_serve(
            #[case] inputs: Vec<TensorInfo>,
            #[case] outputs: Vec<TensorInfo>,
            #[case] expected_error: &str,
        ) {
            let info = ModelInfo::from_lists(inputs, outputs);

            assert_eq!(info.unwrap_err(), expected_error);
        }
    }

    mod queue_capacity {
        use crate::grpc::proto::model_config::SchedulingChoice;
        use crate::grpc::proto::{ModelConfig, ModelDynamicBatching, ModelQueuePolicy};
        use crate::model::queue_capacity;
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
        use crate::grpc::proto::model_config::SchedulingChoice;
        use crate::grpc::proto::{ModelConfig, ModelDynamicBatching, ModelQueuePolicy};
        use crate::model::request_timeout;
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
