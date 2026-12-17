use std::{
    iter,
    sync::{Arc, Mutex, OnceLock},
    thread::{self, JoinHandle},
};

use tokio::{sync::mpsc, task};

use crate::{
    backend::load_instance,
    engine::{Error, InferError, JobQueue, batcher, gpu_worker},
    grpc::proto::ModelConfig,
    repository::{ModelEntry, Settings},
    tensor::{DataType, Dim},
};

pub struct Pipeline {
    batcher: JoinHandle<()>,
    workers: Vec<JoinHandle<()>>,
}

impl Pipeline {
    pub async fn join(self) {
        let threads = iter::once(self.batcher).chain(self.workers);
        let _ = task::spawn_blocking(move || {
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
    pub info: Arc<OnceLock<Result<ModelInfo, String>>>,
    pub version: u64,
    pub platform: String,
    pub settings: Settings,
    pub config: Arc<ModelConfig>,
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
        let delay = entry.settings.delay;
        let instances = entry.settings.instances;

        let (queue, job_rx) = JobQueue::new(entry.settings.queue_capacity);
        let (batch_tx, batch_rx) = mpsc::channel(1);
        let (ready_tx, ready_rx) = mpsc::channel::<()>(1);
        let info = Arc::new(OnceLock::<Result<ModelInfo, String>>::new());
        let loaded = info.clone();
        let max_batch = move || match loaded.get() {
            Some(Ok(info)) => info.max_batch,
            _ => 1,
        };
        let batcher = thread::spawn(move || batcher(job_rx, ready_rx, batch_tx, delay, max_batch));

        let model = Model {
            name: config.name.clone(),
            queue,
            info,
            version: entry.version,
            platform: config.platform.clone(),
            settings: entry.settings.clone(),
            config: Arc::new(config.clone()),
        };
        let batch_rx = Arc::new(Mutex::new(batch_rx));
        let entry = Arc::new(entry);
        let workers = (0..instances)
            .map(|_| {
                let batch_rx = batch_rx.clone();
                let ready_tx = ready_tx.clone();
                let info = model.info.clone();
                let entry = entry.clone();
                thread::spawn(move || match load_instance(&entry) {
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

    pub fn narrowed_by(mut self, config: &ModelConfig) -> Result<Self, Error> {
        let model = &config.name;
        if !config.input.is_empty() && config.input.len() != self.inputs.len() {
            return Err(format!(
                "unable to load model '{model}', configuration expects {} inputs, model provides {}",
                config.input.len(),
                self.inputs.len()
            ));
        }
        let batched = self.batched;
        for io in &config.input {
            narrow(
                &mut self.inputs,
                "input",
                (&io.name, io.data_type, &io.dims),
                model,
                batched,
            )?;
        }
        for io in &config.output {
            narrow(
                &mut self.outputs,
                "output",
                (&io.name, io.data_type, &io.dims),
                model,
                batched,
            )?;
        }
        Ok(self)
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

fn narrow(
    tensors: &mut [TensorInfo],
    kind: &str,
    (name, data_type, dims): (&str, i32, &[i64]),
    model: &str,
    batched: bool,
) -> Result<(), Error> {
    let allowed = tensors
        .iter()
        .map(|t| t.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let tensor = tensors.iter_mut().find(|t| t.name == name).ok_or_else(|| {
        format!("unexpected inference {kind} '{name}', allowed {kind}s are: {allowed}")
    })?;

    let expected = crate::grpc::proto::DataType::try_from(data_type)
        .map_or("TYPE_INVALID", |t| t.as_str_name());
    let provided = format!("TYPE_{}", tensor.datatype.as_str());
    if expected != provided {
        return Err(format!(
            "unable to load model '{model}', configuration expects datatype {expected} for {kind} '{name}', model provides {provided}"
        ));
    }

    let item = (tensor.item.len() == dims.len())
        .then(|| {
            tensor
                .item
                .iter()
                .zip(dims)
                .map(|(dim, &size)| dim.narrowed(size))
                .collect::<Option<Vec<_>>>()
        })
        .flatten();
    let Some(item) = item else {
        let shape = |dims: &[i64]| format!("{dims:?}").replace(' ', "");
        let declared = tensor.declared(batched);
        let configured = if batched {
            let full: Vec<i64> = iter::once(-1).chain(dims.iter().copied()).collect();
            format!(
                "{} dimensions (an initial batch dimension because max_batch_size > 0 followed by the explicit tensor shape, making complete shape {})",
                full.len(),
                shape(&full)
            )
        } else {
            format!("{} dimensions (shape {})", dims.len(), shape(dims))
        };
        return Err(format!(
            "model '{model}', tensor '{name}': the model expects {} dimensions (shape {}) but the model configuration specifies {configured}",
            declared.len(),
            shape(&declared)
        ));
    };
    tensor.item = item;
    Ok(())
}

#[cfg(test)]
impl Pipeline {
    /// Nothing to drain.
    pub(crate) fn stub() -> Pipeline {
        Pipeline {
            batcher: thread::spawn(|| {}),
            workers: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    mod tensor_info {
        use rstest::rstest;

        use crate::{
            model::TensorInfo,
            tensor::{DataType, Dim},
        };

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
        use crate::{
            model::{ModelInfo, TensorInfo},
            tensor::{DataType, Dim},
        };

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

    mod narrowed_by {
        use crate::{
            grpc::proto::{DataType as Proto, ModelConfig, ModelInput, ModelOutput},
            model::{ModelInfo, TensorInfo},
            tensor::{DataType, Dim},
        };

        fn model() -> ModelInfo {
            let tensor = |name: &str, dims: &[i64]| {
                TensorInfo::new(name.to_string(), DataType::Fp32, dims).unwrap()
            };
            ModelInfo {
                inputs: vec![tensor("x", &[-1, -1, 4])],
                outputs: vec![tensor("y", &[-1, -1]), tensor("z", &[-1, 2])],
                batched: true,
                max_batch: 8,
            }
        }

        fn input(name: &str, data_type: Proto, dims: &[i64]) -> ModelInput {
            ModelInput {
                name: name.to_string(),
                data_type: data_type as i32,
                dims: dims.to_vec(),
                ..Default::default()
            }
        }

        fn narrowed(
            inputs: Vec<ModelInput>,
            outputs: Vec<ModelOutput>,
        ) -> Result<ModelInfo, String> {
            model().narrowed_by(&ModelConfig {
                name: "m".to_string(),
                input: inputs,
                output: outputs,
                ..Default::default()
            })
        }

        #[test]
        fn listed_dims_narrow_the_model_dims() {
            let info = narrowed(vec![input("x", Proto::TypeFp32, &[224, -1])], vec![]).unwrap();

            assert_eq!(info.inputs[0].item, [Dim::Fixed(224), Dim::Fixed(4)]);
        }

        #[test]
        fn a_config_may_list_only_some_outputs() {
            let output = ModelOutput {
                name: "z".to_string(),
                data_type: Proto::TypeFp32 as i32,
                dims: vec![2],
                ..Default::default()
            };

            let info = narrowed(vec![], vec![output]).unwrap();

            assert_eq!(info.outputs, model().outputs);
        }

        #[test]
        fn a_config_must_list_every_input() {
            let mut info = model();
            info.inputs.push(info.inputs[0].clone());
            info.inputs[1].name = "w".to_string();
            let config = ModelConfig {
                name: "m".to_string(),
                input: vec![input("x", Proto::TypeFp32, &[-1, 4])],
                ..Default::default()
            };

            let error = info.narrowed_by(&config).unwrap_err();

            assert_eq!(
                error,
                "unable to load model 'm', configuration expects 1 inputs, model provides 2"
            );
        }

        #[test]
        fn an_unknown_name_names_the_allowed_ones() {
            let error = narrowed(
                vec![],
                vec![ModelOutput {
                    name: "nope".to_string(),
                    ..Default::default()
                }],
            )
            .unwrap_err();

            assert_eq!(
                error,
                "unexpected inference output 'nope', allowed outputs are: y, z"
            );
        }

        #[test]
        fn another_data_type_fails_with_tritons_message() {
            let error = narrowed(vec![input("x", Proto::TypeInt64, &[-1, 4])], vec![]).unwrap_err();

            assert_eq!(
                error,
                "unable to load model 'm', configuration expects datatype TYPE_INT64 for input 'x', model provides TYPE_FP32"
            );
        }

        #[test]
        fn another_rank_fails_with_tritons_message() {
            let error =
                narrowed(vec![input("x", Proto::TypeFp32, &[-1, -1, 4])], vec![]).unwrap_err();

            assert_eq!(
                error,
                "model 'm', tensor 'x': the model expects 3 dimensions (shape [-1,-1,4]) but the model configuration specifies 4 dimensions (an initial batch dimension because max_batch_size > 0 followed by the explicit tensor shape, making complete shape [-1,-1,-1,4])"
            );
        }

        #[test]
        fn a_conflicting_size_fails_the_load() {
            let error = narrowed(vec![input("x", Proto::TypeFp32, &[-1, 5])], vec![]).unwrap_err();

            assert!(error.contains("tensor 'x'"), "{error}");
        }
    }

    mod from_lists {
        use rstest::rstest;

        use crate::{
            model::{ModelInfo, TensorInfo},
            tensor::DataType,
        };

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
}
