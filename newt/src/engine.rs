use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{
    OwnedSemaphorePermit, Semaphore, mpsc,
    oneshot::{self, Sender},
};

use crate::tensor::Tensor;

mod batcher;
mod worker;

pub use batcher::batcher;
pub use worker::gpu_worker;

pub(crate) type OutputTensor = Tensor;
pub(crate) type Error = String;
type Batch = Vec<Job>;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct InferenceOutput {
    pub(crate) tensors: Vec<OutputTensor>,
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

#[derive(Debug, thiserror::Error)]
pub(crate) enum InferError {
    #[error("{0}")]
    BadRequest(String),
    #[error("Request for unknown model: '{0}' is not found")]
    UnknownModel(String),
    #[error("Request for unknown model: '{name}' version {version} is not found")]
    UnknownModelVersion { name: String, version: String },
    #[error("queue is full")]
    QueueFull,
    #[error("worker unavailable")]
    WorkerUnavailable,
    #[error("request timed out")]
    Timeout,
    #[error("{0}")]
    Worker(String),
    #[error("model {0} is not ready")]
    ModelNotReady(String),
    #[error("model {name} failed to load: {reason}")]
    ModelFailed { name: String, reason: String },
}

impl InferError {
    pub(crate) fn log(&self, model: &str) {
        match self {
            InferError::Worker(_) | InferError::WorkerUnavailable => {
                tracing::error!(model = %model, error = %self, "request failed");
            }
            InferError::BadRequest(_)
            | InferError::UnknownModel(_)
            | InferError::UnknownModelVersion { .. }
            | InferError::QueueFull
            | InferError::Timeout
            | InferError::ModelNotReady(_)
            | InferError::ModelFailed { .. } => {
                tracing::warn!(model = %model, error = %self, "request rejected");
            }
        }
    }
}

pub struct Job {
    pub reply: Sender<Result<InferenceOutput, Error>>,
    pub tensors: Vec<Tensor>,
    pub batch_size: usize,
    pub deadline: Option<std::time::Instant>,
    pub admission_timestamp: std::time::Instant,
    pub request_span: tracing::Span,
    pub phase: tracing::Span,
    pub(crate) permit: Option<OwnedSemaphorePermit>,
}

impl Job {
    fn new(
        reply_tx: oneshot::Sender<Result<InferenceOutput, Error>>,
        tensors: Vec<Tensor>,
        batch_size: usize,
        deadline: Option<std::time::Instant>,
    ) -> Self {
        let admission_timestamp = std::time::Instant::now();
        let request_span = tracing::Span::current();
        let phase = tracing::info_span!(parent: &request_span, "queue_wait");
        Self {
            reply: reply_tx,
            tensors,
            batch_size,
            deadline,
            admission_timestamp,
            request_span,
            phase,
            permit: None,
        }
    }

    fn start_batch(&mut self) {
        self.phase = tracing::info_span!(parent: &self.request_span, "batch");
    }

    fn same_item_dims(&self, other: &Job) -> bool {
        self.tensors
            .iter()
            .zip(&other.tensors)
            .all(|(mine, theirs)| mine.shape().dims().get(1..) == theirs.shape().dims().get(1..))
    }
}

#[derive(Clone)]
pub struct JobQueue {
    tx: mpsc::Sender<Job>,
    permits: Arc<Semaphore>,
}

impl JobQueue {
    pub fn new(capacity: usize) -> (Self, mpsc::Receiver<Job>) {
        let (tx, rx) = mpsc::channel(capacity);
        let permits = Arc::new(Semaphore::new(capacity));
        (Self { tx, permits }, rx)
    }

    pub(crate) fn send(&self, mut job: Job) -> Result<(), InferError> {
        let permit = self
            .permits
            .clone()
            .try_acquire_owned()
            .map_err(|_| InferError::QueueFull)?;
        job.permit = Some(permit);
        self.tx.try_send(job).map_err(|error| match error {
            mpsc::error::TrySendError::Full(_) => InferError::QueueFull,
            mpsc::error::TrySendError::Closed(_) => InferError::WorkerUnavailable,
        })
    }
}

pub(crate) async fn submit(
    queue: &JobQueue,
    tensors: Vec<Tensor>,
    batch_size: usize,
    timeout: Option<Duration>,
) -> Result<InferenceOutput, InferError> {
    let deadline = timeout.map(|t| std::time::Instant::now() + t);
    let (sender, receiver) = oneshot::channel();
    let job = Job::new(sender, tensors, batch_size, deadline);

    queue.send(job)?;

    let reply = match deadline {
        Some(deadline) => tokio::time::timeout_at(deadline.into(), receiver)
            .await
            .map_err(|_| InferError::Timeout)?,
        None => receiver.await,
    };

    match reply {
        Ok(Ok(output)) => Ok(output),
        Ok(Err(error)) => Err(InferError::Worker(error)),
        Err(_) => Err(InferError::WorkerUnavailable),
    }
}

#[cfg(test)]
mod tests;
