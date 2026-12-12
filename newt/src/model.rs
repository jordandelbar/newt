use std::time::Duration;

#[cfg(test)]
use crate::engine::Job;
use crate::engine::{Error, InferError, JobQueue, batcher, gpu_worker};
use crate::grpc::proto::{ModelConfig, ModelQueuePolicy, model_config::SchedulingChoice};
use crate::repository::ModelEntry;
use crate::tensor::{DataType, Dim};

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
    pub queue: JobQueue,
    pub info: std::sync::Arc<std::sync::OnceLock<Result<ModelInfo, String>>>,
    pub version: u64,
    pub platform: String,
    pub timeout: Option<Duration>,
    pub config: std::sync::Arc<ModelConfig>,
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
        let delay = batching_delay(config);
        let instances = config.instance_group.first().map_or(1, |g| g.count.max(1)) as usize;

        let (queue, job_rx) = JobQueue::new(queue_capacity(config));
        let (batch_tx, batch_rx) = tokio::sync::mpsc::channel(1);
        let (ready_tx, ready_rx) = tokio::sync::mpsc::channel::<()>(1);
        let info = std::sync::Arc::new(std::sync::OnceLock::<Result<ModelInfo, String>>::new());
        let loaded = info.clone();
        let max_batch = move || match loaded.get() {
            Some(Ok(info)) => info.max_batch,
            _ => 1,
        };
        let batcher =
            std::thread::spawn(move || batcher(job_rx, ready_rx, batch_tx, delay, max_batch));
        let timeout = request_timeout(config);

        let model = Model {
            name: config.name.clone(),
            queue,
            info,
            version: entry.version,
            platform: config.platform.clone(),
            timeout,
            config: std::sync::Arc::new(config.clone()),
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

pub(crate) fn queue_policy(config: &ModelConfig) -> ModelQueuePolicy {
    match &config.scheduling_choice {
        Some(SchedulingChoice::DynamicBatching(d)) => d.default_queue_policy.unwrap_or_default(),
        _ => ModelQueuePolicy::default(),
    }
}

pub(crate) fn batching_delay(config: &ModelConfig) -> Option<Duration> {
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

#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub datatype: DataType,
    pub item: Vec<Dim>,
}

impl TensorInfo {
    pub fn new(name: String, datatype: DataType, dims: &[i64]) -> Result<Self, Error> {
        let error = format!(
            "{name}: expected a dynamic batch then item dimensions that are positive or -1, got {dims:?}"
        );
        match dims.split_first() {
            Some((&-1, rest)) if !rest.is_empty() => {
                Self::with_item(name, datatype, rest).ok_or(error)
            }
            _ => Err(error),
        }
    }

    pub fn unbatched(name: String, datatype: DataType, dims: &[i64]) -> Result<Self, Error> {
        if dims.is_empty() {
            return Err(format!(
                "{name}: a model without batching needs at least one dimension"
            ));
        }
        let error = format!("{name}: expected dimensions that are positive or -1, got {dims:?}");
        Self::with_item(name, datatype, dims).ok_or(error)
    }

    fn with_item(name: String, datatype: DataType, dims: &[i64]) -> Option<Self> {
        let item = dims
            .iter()
            .map(|&d| match d {
                -1 => Some(Dim::Any),
                d if d > 0 => Some(Dim::Fixed(d as usize)),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            name,
            datatype,
            item,
        })
    }

    pub fn admits(&self, item: &[usize]) -> bool {
        item.len() == self.item.len()
            && self
                .item
                .iter()
                .zip(item)
                .all(|(dim, &size)| dim.admits(size))
    }

    pub fn out_of_profile(&self, item: &[usize]) -> Option<OutOfProfile> {
        if item.len() != self.item.len() {
            return None;
        }
        let mut first = None;
        for (index, (dim, &size)) in self.item.iter().zip(item).enumerate() {
            match *dim {
                _ if dim.admits(size) => {}
                Dim::Bounded { min, max } => {
                    first.get_or_insert(OutOfProfile {
                        dim: index,
                        size,
                        min,
                        max,
                    });
                }
                _ => return None,
            }
        }
        first
    }

    pub fn bounded_by(mut self, min: &[i64], max: &[i64]) -> Self {
        for (index, dim) in self.item.iter_mut().enumerate() {
            if *dim == Dim::Any {
                *dim = Dim::Bounded {
                    min: min[index] as usize,
                    max: max[index] as usize,
                };
            }
        }
        self
    }

    pub fn declared(&self, batched: bool) -> Vec<i64> {
        batched
            .then_some(-1)
            .into_iter()
            .chain(self.item.iter().map(|dim| match dim {
                Dim::Any | Dim::Bounded { .. } => -1,
                Dim::Fixed(size) => *size as i64,
            }))
            .collect()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct OutOfProfile {
    pub dim: usize,
    pub size: usize,
    pub min: usize,
    pub max: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
    pub batched: bool,
    pub max_batch: usize,
}

// TODO: to make configurable with default
pub const AUTOFILLED_MAX_BATCH: usize = 4;

pub struct DeclaredTensor {
    pub name: String,
    pub datatype: DataType,
    pub dims: Vec<i64>,
}

impl ModelInfo {
    pub fn from_lists(inputs: Vec<TensorInfo>, outputs: Vec<TensorInfo>) -> Result<Self, Error> {
        if inputs.is_empty() {
            return Err("this server requires at least one input".to_string());
        }
        if outputs.is_empty() {
            return Err("this server requires at least one output".to_string());
        }
        Ok(Self {
            inputs,
            outputs,
            batched: true,
            max_batch: 1,
        })
    }

    pub fn from_model(
        inputs: Vec<DeclaredTensor>,
        outputs: Vec<DeclaredTensor>,
        config: &ModelConfig,
        autofill: usize,
    ) -> Result<Self, Error> {
        let listed = !config.input.is_empty() && !config.output.is_empty();
        let batchable = inputs
            .iter()
            .chain(&outputs)
            .all(|tensor| tensor.dims.first() == Some(&-1));
        let max_batch = match config.max_batch_size {
            0 if batchable && !listed => {
                tracing::warn!(
                    model = %config.name,
                    max_batch_size = autofill,
                    "autofilled max_batch_size since the model supports batching and the config sets none"
                );
                autofill
            }
            size => usize::try_from(size).map_err(|_| "max_batch_size must not be negative")?,
        };
        let batched = max_batch > 0;
        let build = |tensor: DeclaredTensor| {
            if batched {
                TensorInfo::new(tensor.name, tensor.datatype, &tensor.dims)
            } else {
                TensorInfo::unbatched(tensor.name, tensor.datatype, &tensor.dims)
            }
        };
        let inputs = inputs.into_iter().map(build).collect::<Result<_, _>>()?;
        let outputs = outputs.into_iter().map(build).collect::<Result<_, _>>()?;
        Ok(Self {
            batched,
            max_batch: max_batch.max(1),
            ..Self::from_lists(inputs, outputs)?
        })
    }

    #[cfg(any(test, feature = "ort-cuda"))]
    pub fn has_dynamic_item_dims(&self) -> bool {
        self.inputs
            .iter()
            .chain(&self.outputs)
            .flat_map(|tensor| &tensor.item)
            .any(|dim| !matches!(dim, Dim::Fixed(_)))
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
        let (queue, jobs) = JobQueue::new(100);
        let info = match load {
            Load::Loading => std::sync::OnceLock::new(),
            Load::Loaded(info) => std::sync::OnceLock::from(Ok(info)),
            Load::Failed(reason) => std::sync::OnceLock::from(Err(reason.to_string())),
        };
        let model = Model {
            name: name.to_string(),
            queue,
            info: std::sync::Arc::new(info),
            version: 1,
            platform: "onnxruntime_onnx".to_string(),
            timeout: Some(Duration::from_millis(500)),
            config: std::sync::Arc::new(ModelConfig {
                name: name.to_string(),
                platform: "onnxruntime_onnx".to_string(),
                ..Default::default()
            }),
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
        request_span: tracing::Span::none(),
        phase: tracing::Span::none(),
        permit: None,
    }
}

#[cfg(all(test, any(feature = "ort", feature = "tract")))]
pub(crate) fn batched_config(max_batch_size: i32) -> ModelConfig {
    ModelConfig {
        max_batch_size,
        ..Default::default()
    }
}

#[cfg(test)]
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
mod tests {
    mod tensor_info {
        use crate::model::TensorInfo;
        use crate::tensor::{DataType, Dim};
        use rstest::rstest;

        fn declared(dims: &[i64]) -> TensorInfo {
            TensorInfo::new("x".to_string(), DataType::Fp32, dims).unwrap()
        }

        fn with_item(item: Vec<Dim>) -> TensorInfo {
            TensorInfo {
                name: "x".to_string(),
                datatype: DataType::Fp32,
                item,
            }
        }

        #[test]
        fn new_keeps_the_item_dims_without_the_batch() {
            assert_eq!(
                declared(&[-1, 3, 224]).item,
                vec![Dim::Fixed(3), Dim::Fixed(224)]
            );
        }

        #[rstest]
        #[case::fixed_batch(&[1, 100, 80])]
        #[case::no_item_dims(&[-1])]
        #[case::no_dims(&[])]
        #[case::zero_item_dim(&[-1, 0])]
        #[case::negative_item_dim(&[-1, -2])]
        fn new_refuses_anything_but_a_dynamic_batch_then_positive_or_any_dims(
            #[case] dims: &[i64],
        ) {
            assert_eq!(
                TensorInfo::new("scores".to_string(), DataType::Fp32, dims).unwrap_err(),
                format!(
                    "scores: expected a dynamic batch then item dimensions that are positive or -1, got {dims:?}"
                )
            );
        }

        #[test]
        fn new_reads_a_minus_one_item_dim_as_any() {
            assert_eq!(
                declared(&[-1, 3, -1, -1]).item,
                vec![Dim::Fixed(3), Dim::Any, Dim::Any]
            );
        }

        #[rstest]
        #[case::same_dims(vec![2, 3, 4], true)]
        #[case::different_dim(vec![1, 3, 5], false)]
        #[case::fewer_dims(vec![1, 3], false)]
        #[case::more_dims(vec![1, 3, 4, 1], false)]
        fn admits_a_shape_with_the_same_fixed_dims(#[case] dims: Vec<usize>, #[case] fits: bool) {
            assert_eq!(declared(&[-1, 3, 4]).admits(&dims[1..]), fits);
        }

        #[rstest]
        #[case::any_size(vec![1, 7, 4], true)]
        #[case::zero_size(vec![1, 0, 4], true)]
        #[case::fixed_dim_differs(vec![1, 7, 5], false)]
        fn admits_any_size_where_the_dim_is_any(#[case] dims: Vec<usize>, #[case] fits: bool) {
            let info = with_item(vec![Dim::Any, Dim::Fixed(4)]);
            assert_eq!(info.admits(&dims[1..]), fits);
        }

        #[rstest]
        #[case::lower_bound(vec![1, 16], true)]
        #[case::upper_bound(vec![1, 256], true)]
        #[case::inside(vec![1, 128], true)]
        #[case::below(vec![1, 15], false)]
        #[case::above(vec![1, 257], false)]
        #[case::zero(vec![1, 0], false)]
        fn admits_sizes_within_the_bounds_where_the_dim_is_bounded(
            #[case] dims: Vec<usize>,
            #[case] fits: bool,
        ) {
            let info = with_item(vec![Dim::Bounded { min: 16, max: 256 }]);
            assert_eq!(info.admits(&dims[1..]), fits);
        }

        #[test]
        fn bounded_by_turns_each_any_dim_into_its_profile_range() {
            let info = declared(&[-1, 3, -1, -1]).bounded_by(&[3, 16, 32], &[3, 256, 512]);

            assert_eq!(
                info.item,
                vec![
                    Dim::Fixed(3),
                    Dim::Bounded { min: 16, max: 256 },
                    Dim::Bounded { min: 32, max: 512 }
                ]
            );
        }

        #[rstest]
        #[case::fixed(vec![Dim::Fixed(3), Dim::Fixed(224)], vec![-1, 3, 224])]
        #[case::any(vec![Dim::Fixed(3), Dim::Any, Dim::Any], vec![-1, 3, -1, -1])]
        #[case::bounded(vec![Dim::Bounded { min: 16, max: 256 }], vec![-1, -1])]
        fn declared_puts_back_the_dynamic_batch(#[case] item: Vec<Dim>, #[case] dims: Vec<i64>) {
            assert_eq!(with_item(item).declared(true), dims);
        }
    }

    mod has_dynamic_item_dims {
        use crate::model::{ModelInfo, TensorInfo};
        use crate::tensor::{DataType, Dim};

        fn tensor(name: &str, shape: &[i64]) -> TensorInfo {
            TensorInfo::new(name.to_string(), DataType::Fp32, shape).unwrap()
        }

        #[test]
        fn fixed_item_dims_everywhere_are_not_dynamic() {
            assert!(!ModelInfo::resnet().has_dynamic_item_dims());
        }

        #[test]
        fn a_dynamic_input_dim_is_dynamic() {
            let info = ModelInfo {
                batched: true,
                max_batch: 1,
                inputs: vec![tensor("image", &[-1, 3, -1, -1])],
                outputs: vec![tensor("logits", &[-1, 1000])],
            };
            assert!(info.has_dynamic_item_dims());
        }

        #[test]
        fn a_dynamic_output_dim_alone_is_dynamic() {
            let info = ModelInfo {
                batched: true,
                max_batch: 1,
                inputs: vec![tensor("image", &[-1, 3, 640, 640])],
                outputs: vec![tensor("boxes", &[-1, -1, 4])],
            };
            assert!(info.has_dynamic_item_dims());
        }

        #[test]
        fn a_bounded_dim_is_dynamic() {
            let mut info = ModelInfo::resnet();
            info.inputs[0].item[1] = Dim::Bounded { min: 16, max: 256 };
            assert!(info.has_dynamic_item_dims());
        }
    }

    mod from_lists {
        use crate::model::{ModelInfo, TensorInfo};
        use crate::tensor::DataType;
        use rstest::rstest;

        fn tensor(name: &str, shape: &[i64]) -> TensorInfo {
            TensorInfo::new(name.to_string(), DataType::Fp32, shape).unwrap()
        }

        #[test]
        fn keeps_the_one_batched_input_and_output() {
            let (input, output) = (tensor("image", &[-1, 4]), tensor("logits", &[-1, 2]));

            let info = ModelInfo::from_lists(vec![input.clone()], vec![output.clone()]);

            assert_eq!(
                info.unwrap(),
                ModelInfo {
                    batched: true,
                    max_batch: 1,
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
                    batched: true,
                    max_batch: 1,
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

            assert_eq!(
                info,
                ModelInfo {
                    inputs,
                    outputs,
                    batched: true,
                    max_batch: 1,
                }
            );
        }

        #[test]
        fn rejects_no_outputs() {
            let info = ModelInfo::from_lists(vec![tensor("image", &[-1, 4])], vec![]);

            assert_eq!(
                info.unwrap_err(),
                "this server requires at least one output"
            );
        }

        #[rstest]
        #[case::no_input(
            vec![],
            vec![tensor("logits", &[-1, 2])],
            "this server requires at least one input"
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

    mod batching_delay {
        use std::time::Duration;

        use crate::grpc::proto::model_config::SchedulingChoice;
        use crate::grpc::proto::{ModelConfig, ModelDynamicBatching, ModelInput, ModelOutput};
        use crate::model::batching_delay;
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
