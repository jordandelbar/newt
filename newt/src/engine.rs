use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{
    OwnedSemaphorePermit, Semaphore, mpsc,
    oneshot::{self, Sender},
};

use crate::{backend::ModelInstance, metrics::METRICS, tensor::Tensor};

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

const POLL: Duration = Duration::from_micros(50);
const GPU_SPIN_WINDOW: Duration = Duration::from_micros(100);
const GPU_POLL_INTERVAL: Duration = Duration::from_micros(20);

struct PendingBatch {
    jobs: Batch,
    rows: usize,
    sealed: bool,
    deadline: std::time::Instant,
}

impl PendingBatch {
    fn new(job: Job, delay: Option<Duration>, max_batch: usize) -> Self {
        let rows = job.batch_size;
        Self {
            deadline: job.admission_timestamp + delay.unwrap_or(Duration::ZERO),
            rows,
            sealed: delay.is_none() || rows >= max_batch,
            jobs: vec![job],
        }
    }

    fn open_for(&self, job: &Job) -> bool {
        !self.sealed && self.jobs[0].same_item_dims(job)
    }

    fn push(&mut self, job: Job, max_batch: usize) {
        self.rows += job.batch_size;
        self.sealed = self.rows >= max_batch;
        self.jobs.push(job);
    }

    fn expired(&self, now: std::time::Instant) -> bool {
        now >= self.deadline
    }

    fn into_jobs(self) -> Batch {
        let mut jobs = self.jobs;
        for job in &mut jobs {
            job.permit = None;
        }
        jobs
    }
}

struct PendingBatches {
    batches: Vec<PendingBatch>,
    delay: Option<Duration>,
    max_batch: usize,
}

impl PendingBatches {
    fn new(delay: Option<Duration>, max_batch: usize) -> Self {
        Self {
            batches: Vec::new(),
            delay,
            max_batch,
        }
    }

    fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    fn add_job(&mut self, mut job: Job) {
        job.start_batch();
        if let Some(open) = self.batches.iter_mut().find(|batch| batch.open_for(&job)) {
            if open.rows + job.batch_size <= self.max_batch {
                open.push(job, self.max_batch);
                return;
            }
            open.sealed = true;
        }
        self.batches
            .push(PendingBatch::new(job, self.delay, self.max_batch));
    }

    fn oldest(&self) -> Option<usize> {
        (0..self.batches.len()).min_by_key(|&i| self.batches[i].deadline)
    }

    fn pick(&self, now: std::time::Instant, closed: bool) -> Option<usize> {
        let oldest = self.oldest()?;
        if closed || self.batches[oldest].expired(now) {
            return Some(oldest);
        }
        let sealed = (0..self.batches.len())
            .filter(|&i| self.batches[i].sealed)
            .min_by_key(|&i| self.batches[i].deadline);
        if sealed.is_some() {
            return sealed;
        }
        (self.batches.len() > 1).then_some(oldest)
    }

    fn time_left(&self, now: std::time::Instant) -> Duration {
        self.oldest().map_or(Duration::ZERO, |i| {
            self.batches[i].deadline.saturating_duration_since(now)
        })
    }

    fn take(&mut self, index: usize) -> Batch {
        self.batches.remove(index).into_jobs()
    }
}

fn drain(job_rx: &mut mpsc::Receiver<Job>, pending: &mut PendingBatches) -> bool {
    loop {
        match job_rx.try_recv() {
            Ok(job) => pending.add_job(job),
            Err(mpsc::error::TryRecvError::Empty) => return false,
            Err(mpsc::error::TryRecvError::Disconnected) => return true,
        }
    }
}

pub fn batcher(
    mut job_rx: mpsc::Receiver<Job>,
    mut ready_rx: mpsc::Receiver<()>,
    batch_tx: mpsc::Sender<Batch>,
    delay: Option<std::time::Duration>,
    max_batch: impl FnOnce() -> usize,
) {
    if ready_rx.blocking_recv().is_none() {
        return;
    }
    let mut pending = PendingBatches::new(delay, max_batch());

    loop {
        if pending.is_empty() {
            match job_rx.blocking_recv() {
                Some(job) => pending.add_job(job),
                None => return,
            }
        }

        let next = loop {
            let closed = drain(&mut job_rx, &mut pending);
            let now = std::time::Instant::now();
            if let Some(index) = pending.pick(now, closed) {
                break index;
            }
            std::thread::sleep(POLL.min(pending.time_left(now)));
        };

        if batch_tx.blocking_send(pending.take(next)).is_err() {
            return;
        }
        if ready_rx.blocking_recv().is_none() {
            return;
        };
    }
}

struct InFlight {
    replies: Vec<Sender<Result<InferenceOutput, Error>>>,
    started: std::time::Instant,
    _compute: Vec<tracing::Span>,
}

pub fn gpu_worker(
    batch_rx: std::sync::Arc<std::sync::Mutex<mpsc::Receiver<Batch>>>,
    ready_tx: mpsc::Sender<()>,
    mut instance: impl ModelInstance,
) {
    let mut in_flight = std::collections::VecDeque::<InFlight>::new();
    let mut last_event = std::time::Instant::now();
    let mut requested = false;
    loop {
        if !requested && in_flight.len() < instance.depth() {
            if ready_tx.blocking_send(()).is_err() {
                break;
            }
            requested = true;
        }

        let next = if in_flight.is_empty() {
            match batch_rx.lock().unwrap().blocking_recv() {
                Some(batch) => Some(batch),
                None => break,
            }
        } else if requested {
            match batch_rx.try_lock() {
                Ok(mut rx) => match rx.try_recv() {
                    Ok(batch) => Some(batch),
                    Err(mpsc::error::TryRecvError::Empty) => None,
                    Err(mpsc::error::TryRecvError::Disconnected) => break,
                },
                Err(_) => None,
            }
        } else {
            None
        };

        match next {
            Some(batch) => {
                requested = false;
                start(&mut instance, batch, &mut in_flight);
                last_event = std::time::Instant::now();
            }
            None if in_flight.len() == instance.depth() || instance.ready() => {
                finish_oldest(&mut instance, &mut in_flight);
                last_event = std::time::Instant::now();
            }
            None if last_event.elapsed() < GPU_SPIN_WINDOW => std::thread::yield_now(),
            None => std::thread::sleep(GPU_POLL_INTERVAL),
        }
    }
    while !in_flight.is_empty() {
        finish_oldest(&mut instance, &mut in_flight);
    }
}

fn start(
    instance: &mut impl ModelInstance,
    batch: Batch,
    in_flight: &mut std::collections::VecDeque<InFlight>,
) {
    let batch = live_jobs(batch);
    if batch.is_empty() {
        return;
    }
    let rows: usize = batch.iter().map(|job| job.batch_size).sum();
    METRICS.batch_size.observe(rows as f64);
    let compute = batch
        .iter()
        .map(|job| tracing::info_span!(parent: &job.request_span, "compute", batch_size = rows))
        .collect();
    let mut inputs: Vec<Vec<Tensor>> = (0..batch[0].tensors.len())
        .map(|_| Vec::with_capacity(batch.len()))
        .collect();
    let mut replies = Vec::with_capacity(batch.len());
    let job_rows: Vec<usize> = batch.iter().map(|job| job.batch_size).collect();
    for job in batch {
        for (input, tensor) in inputs.iter_mut().zip(job.tensors) {
            input.push(tensor);
        }
        replies.push(job.reply);
    }
    let started = std::time::Instant::now();
    match instance.submit(inputs, job_rows) {
        Ok(()) => in_flight.push_back(InFlight {
            replies,
            started,
            _compute: compute,
        }),
        Err(error) => fail(replies, &error),
    }
}

fn finish_oldest(
    instance: &mut impl ModelInstance,
    in_flight: &mut std::collections::VecDeque<InFlight>,
) {
    let Some(batch) = in_flight.pop_front() else {
        return;
    };
    let result = instance.collect();

    METRICS
        .compute
        .observe(batch.started.elapsed().as_secs_f64());
    match result {
        Ok(outputs) => {
            for (reply, output) in batch.replies.into_iter().zip(outputs) {
                let _ = reply.send(Ok(output));
            }
        }
        Err(error) => fail(batch.replies, &error),
    }
}

fn fail(replies: Vec<Sender<Result<InferenceOutput, Error>>>, error: &Error) {
    for reply in replies {
        let _ = reply.send(Err(error.clone()));
    }
}

fn live_jobs(batch: Batch) -> Batch {
    batch
        .into_iter()
        .filter_map(|job| {
            if job.reply.is_closed() {
                METRICS
                    .skipped_requests
                    .get_or_create(&vec![("reason".to_string(), "cancelled".to_string())])
                    .inc();
                return None;
            }
            if job
                .deadline
                .is_some_and(|deadline| std::time::Instant::now() >= deadline)
            {
                METRICS
                    .skipped_requests
                    .get_or_create(&vec![("reason".to_string(), "expired".to_string())])
                    .inc();
                let _ = job.reply.send(Err("deadline expired".to_string()));
                return None;
            }
            METRICS
                .queue
                .observe(job.admission_timestamp.elapsed().as_secs_f64());
            Some(job)
        })
        .collect()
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
mod tests {
    use super::*;

    use std::time::Duration;
    use tokio::sync::{mpsc, oneshot};
    use tokio::time::{sleep, timeout};

    const LIMIT: Duration = Duration::from_secs(3);
    const QUIET: Duration = Duration::from_millis(100);
    type Reply = oneshot::Receiver<Result<InferenceOutput, Error>>;

    fn job(value: f32) -> (Job, Reply) {
        let (reply, receiver) = oneshot::channel();
        (
            Job {
                tensors: vec![Tensor::from_f32(&[value], vec![1, 1])],
                batch_size: 1,
                reply,
                deadline: Some(std::time::Instant::now() + Duration::from_secs(30)),
                admission_timestamp: std::time::Instant::now(),
                request_span: tracing::Span::none(),
                phase: tracing::Span::none(),
                permit: None,
            },
            receiver,
        )
    }

    fn expired_job(value: f32) -> (Job, Reply) {
        let (mut request, reply) = job(value);
        request.deadline = Some(std::time::Instant::now() - Duration::from_secs(1));
        (request, reply)
    }

    async fn join_worker(worker: std::thread::JoinHandle<()>) {
        timeout(LIMIT, async {
            while !worker.is_finished() {
                sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("worker did not exit");
        worker.join().expect("worker panicked");
    }

    fn assert_expiry(result: Result<InferenceOutput, Error>) {
        let error = result
            .expect_err("expired request was processed")
            .to_lowercase();
        assert!(
            error.contains("deadline") || error.contains("expir"),
            "error should explain deadline expiry, got: {error}"
        );
    }

    fn only(inputs: Vec<Vec<Tensor>>) -> Vec<Tensor> {
        let [tensors] = <[Vec<Tensor>; 1]>::try_from(inputs).expect("one input");
        tensors
    }

    fn fake_gpu_worker(input: mpsc::Receiver<Batch>, ready: mpsc::Sender<()>) {
        super::gpu_worker(
            std::sync::Arc::new(std::sync::Mutex::new(input)),
            ready,
            crate::backend::Immediate::new(|inputs: Vec<Vec<Tensor>>, _rows: &[usize]| {
                let inputs = only(inputs);
                std::thread::sleep(std::time::Duration::from_millis(
                    10 + 10 * inputs.len() as u64,
                ));
                Ok(inputs
                    .into_iter()
                    .map(|tensor| InferenceOutput::from_f32s(vec![tensor.f32s().collect()]))
                    .collect())
            }),
        );
    }

    mod batcher {
        use super::batcher as server_batcher;
        use super::*;

        use tokio::time::{Instant, sleep_until};

        /// The batcher with a worker that is always ready.
        async fn batcher(
            input: mpsc::Receiver<Job>,
            output: mpsc::Sender<Vec<Job>>,
            delay: impl Into<Option<Duration>>,
            size: usize,
        ) {
            let delay = delay.into();
            let (ready_tx, ready_rx) = mpsc::channel(1);
            let readiness = tokio::spawn(async move { while ready_tx.send(()).await.is_ok() {} });
            tokio::task::spawn_blocking(move || {
                server_batcher(input, ready_rx, output, delay, move || size)
            })
            .await
            .unwrap();
            readiness.await.unwrap();
        }

        /// The batcher with readiness driven by the test.
        struct Harness {
            jobs: mpsc::Sender<Job>,
            ready: mpsc::Sender<()>,
            batches: mpsc::Receiver<Vec<Job>>,
            task: tokio::task::JoinHandle<()>,
        }

        impl Harness {
            fn new(capacity: usize, size: usize, delay: impl Into<Option<Duration>>) -> Self {
                let delay = delay.into();
                let (jobs, input) = mpsc::channel(capacity);
                let (ready, signals) = mpsc::channel(1);
                let (output, batches) = mpsc::channel(1);
                let task = tokio::task::spawn_blocking(move || {
                    server_batcher(input, signals, output, delay, move || size)
                });
                Self {
                    jobs,
                    ready,
                    batches,
                    task,
                }
            }

            async fn next(&mut self) -> Vec<Job> {
                timeout(LIMIT, self.batches.recv()).await.unwrap().unwrap()
            }

            async fn stop(self) {
                drop(self.jobs);
                drop(self.ready);
                drop(self.batches);
                timeout(LIMIT, self.task).await.unwrap().unwrap();
            }
        }

        #[tokio::test]
        async fn full_batch_flushes_without_waiting_for_deadline() {
            let (tx, rx) = mpsc::channel(4);
            let (out, mut batches) = mpsc::channel(1);
            let task = tokio::spawn(batcher(rx, out, Duration::from_secs(30), 4));
            for value in 0..4 {
                tx.try_send(job(value as f32).0).unwrap();
            }
            let batch = timeout(LIMIT, batches.recv()).await.unwrap().unwrap();
            assert_eq!(batch.len(), 4);
            drop(tx);
            timeout(LIMIT, task).await.unwrap().unwrap();
        }

        #[tokio::test]
        async fn partial_batch_waits_for_its_deadline() {
            let delay = Duration::from_millis(100);
            let (tx, rx) = mpsc::channel(4);
            let (out, mut batches) = mpsc::channel(1);
            let start = Instant::now();
            tx.try_send(job(7.0).0).unwrap();
            let task = tokio::spawn(batcher(rx, out, delay, 4));
            let batch = timeout(LIMIT, batches.recv()).await.unwrap().unwrap();
            assert!(start.elapsed() >= delay, "partial batch flushed too early");
            assert_eq!(batch.len(), 1);
            assert_eq!(batch[0].tensors[0], Tensor::from_f32(&[7.0], vec![1, 1]));
            drop(tx);
            timeout(LIMIT, task).await.unwrap().unwrap();
        }

        async fn median_overshoot(delay: Duration) -> Duration {
            let (tx, rx) = mpsc::channel(1);
            let (out, mut batches) = mpsc::channel(1);
            let task = tokio::spawn(batcher(rx, out, delay, 8));
            let mut overshoots = Vec::new();
            for _ in 0..51 {
                let (job, _reply) = job(0.0);
                let admitted = job.admission_timestamp;
                tx.send(job).await.unwrap();
                timeout(LIMIT, batches.recv()).await.unwrap().unwrap();
                overshoots.push(admitted.elapsed().saturating_sub(delay));
            }
            drop(tx);
            timeout(LIMIT, task).await.unwrap().unwrap();
            overshoots.sort();
            overshoots[overshoots.len() / 2]
        }

        #[tokio::test]
        async fn lone_job_is_not_held_past_its_delay() {
            for delay in [Duration::ZERO, Duration::from_micros(2500)] {
                let overshoot = median_overshoot(delay).await;
                assert!(
                    overshoot < Duration::from_micros(250),
                    "delay {delay:?} overshot by {overshoot:?}"
                );
            }
        }

        #[tokio::test]
        async fn later_arrivals_do_not_restart_the_deadline() {
            let (tx, rx) = mpsc::channel(8);
            let (out, mut batches) = mpsc::channel(1);
            tx.try_send(job(0.0).0).unwrap();
            let task = tokio::spawn(batcher(rx, out, Duration::from_secs(1), 8));
            // Synchronize with consumption of the first job before timing arrivals.
            timeout(LIMIT, async {
                while tx.capacity() != 8 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            let start = Instant::now();
            sleep_until(start + Duration::from_millis(300)).await;
            tx.try_send(job(1.0).0).unwrap();
            sleep_until(start + Duration::from_millis(600)).await;
            tx.try_send(job(2.0).0).unwrap();
            let batch =
                tokio::time::timeout_at(start + Duration::from_millis(1400), batches.recv())
                    .await
                    .expect("later jobs restarted the first job's deadline")
                    .unwrap();
            assert_eq!(batch.len(), 3);
            drop(tx);
            timeout(LIMIT, task).await.unwrap().unwrap();
        }

        #[tokio::test]
        async fn idle_batcher_emits_nothing_and_can_resume() {
            let (tx, rx) = mpsc::channel(1);
            let (out, mut batches) = mpsc::channel(1);
            let task = tokio::spawn(batcher(rx, out, Duration::from_millis(10), 1));
            assert!(timeout(QUIET, batches.recv()).await.is_err());
            tx.try_send(job(3.0).0).unwrap();
            let batch = timeout(LIMIT, batches.recv()).await.unwrap().unwrap();
            assert_eq!(batch.len(), 1);
            assert_eq!(batch[0].tensors[0], Tensor::from_f32(&[3.0], vec![1, 1]));
            drop(tx);
            timeout(LIMIT, task).await.unwrap().unwrap();
        }

        #[tokio::test]
        async fn empty_closed_input_exits_without_an_empty_batch() {
            let (tx, rx) = mpsc::channel(1);
            let (out, mut batches) = mpsc::channel(1);
            drop(tx);
            let task = tokio::spawn(batcher(rx, out, Duration::from_secs(30), 4));
            timeout(LIMIT, task).await.unwrap().unwrap();
            assert!(batches.recv().await.is_none());
        }

        #[tokio::test]
        async fn input_closure_flushes_partial_batch_immediately() {
            let (tx, rx) = mpsc::channel(4);
            let (out, mut batches) = mpsc::channel(1);
            tx.try_send(job(1.0).0).unwrap();
            tx.try_send(job(2.0).0).unwrap();
            drop(tx);
            let task = tokio::spawn(batcher(rx, out, Duration::from_secs(30), 4));
            let batch = timeout(LIMIT, batches.recv()).await.unwrap().unwrap();
            assert_eq!(batch.len(), 2);
            timeout(LIMIT, task).await.unwrap().unwrap();
            assert!(batches.recv().await.is_none());
        }

        #[tokio::test]
        async fn multiple_batches_preserve_every_job_in_order() {
            let (tx, rx) = mpsc::channel(8);
            let (out, mut batches) = mpsc::channel(1);
            for value in 0..8 {
                tx.try_send(job(value as f32).0).unwrap();
            }
            drop(tx);
            let task = tokio::spawn(batcher(rx, out, Duration::from_secs(30), 3));
            let (sizes, values) = timeout(LIMIT, async {
                let mut sizes = Vec::new();
                let mut values = Vec::new();
                while let Some(batch) = batches.recv().await {
                    sizes.push(batch.len());
                    values.extend(
                        batch
                            .into_iter()
                            .map(|job| job.tensors[0].f32s().next().unwrap()),
                    );
                }
                (sizes, values)
            })
            .await
            .unwrap();
            assert_eq!(sizes, vec![3, 3, 2]);
            assert_eq!(values, (0..8).map(|n| n as f32).collect::<Vec<_>>());
            timeout(LIMIT, task).await.unwrap().unwrap();
        }

        fn job_of(batch_size: usize, value: f32) -> Job {
            let (mut job, _) = job(value);
            job.tensors = vec![Tensor::from_f32(
                &vec![value; batch_size],
                vec![batch_size, 1],
            )];
            job.batch_size = batch_size;
            job
        }

        async fn batch_sizes_of(batches: &mut mpsc::Receiver<Vec<Job>>) -> Vec<Vec<usize>> {
            timeout(LIMIT, async {
                let mut sizes = Vec::new();
                while let Some(batch) = batches.recv().await {
                    sizes.push(
                        batch
                            .iter()
                            .map(|job| job.tensors[0].shape().dims()[0])
                            .collect(),
                    );
                }
                sizes
            })
            .await
            .unwrap()
        }

        #[rstest::rstest]
        #[case::a_job_that_does_not_fit_opens_the_next_batch(&[6, 4, 2], vec![vec![6], vec![4, 2]])]
        #[case::no_batch_holds_more_than_max_batch_rows(&[3, 3, 3, 3, 2], vec![vec![3, 3], vec![3, 3, 2]])]
        #[case::a_job_left_over_when_input_closes_is_still_sent(&[6, 4], vec![vec![6], vec![4]])]
        #[tokio::test]
        async fn jobs_are_packed_by_rows_up_to_max_batch(
            #[case] job_sizes: &[usize],
            #[case] expected: Vec<Vec<usize>>,
        ) {
            let (tx, rx) = mpsc::channel(job_sizes.len());
            let (out, mut batches) = mpsc::channel(1);
            for (value, &batch_size) in job_sizes.iter().enumerate() {
                tx.try_send(job_of(batch_size, value as f32)).unwrap();
            }
            drop(tx);

            let task = tokio::spawn(batcher(rx, out, Duration::from_secs(30), 8));
            let sizes = batch_sizes_of(&mut batches).await;

            assert_eq!(sizes, expected);
            timeout(LIMIT, task).await.unwrap().unwrap();
        }

        #[tokio::test]
        async fn a_job_of_max_batch_rows_is_sent_without_waiting() {
            let (tx, rx) = mpsc::channel(1);
            let (out, mut batches) = mpsc::channel(1);
            tx.try_send(job_of(8, 0.0)).unwrap();

            let task = tokio::spawn(batcher(rx, out, Duration::from_secs(30), 8));
            let batch = timeout(LIMIT, batches.recv()).await.unwrap().unwrap();

            assert_eq!(batch.len(), 1);
            assert_eq!(batch[0].tensors[0].shape().dims()[0], 8);
            drop(tx);
            timeout(LIMIT, task).await.unwrap().unwrap();
        }

        #[tokio::test]
        async fn jobs_of_different_sizes_keep_their_arrival_order() {
            let (tx, rx) = mpsc::channel(5);
            let (out, mut batches) = mpsc::channel(1);
            for (batch_size, value) in [(5, 0.0), (1, 1.0), (4, 2.0), (2, 3.0), (7, 4.0)] {
                tx.try_send(job_of(batch_size, value)).unwrap();
            }
            drop(tx);

            let task = tokio::spawn(batcher(rx, out, Duration::from_secs(30), 8));
            let values = timeout(LIMIT, async {
                let mut values = Vec::new();
                while let Some(batch) = batches.recv().await {
                    values.extend(
                        batch
                            .iter()
                            .map(|job| job.tensors[0].f32s().next().unwrap()),
                    );
                }
                values
            })
            .await
            .unwrap();

            assert_eq!(values, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
            timeout(LIMIT, task).await.unwrap().unwrap();
        }

        fn job_with(inputs: &[&[usize]]) -> Job {
            let (mut job, _) = job(0.0);
            job.tensors = inputs
                .iter()
                .map(|dims| Tensor::from_f32(&vec![0.0; dims.iter().product()], dims.to_vec()))
                .collect();
            job.batch_size = inputs[0][0];
            job
        }

        fn item_dims_of(batch: &[Job]) -> Vec<Vec<usize>> {
            batch
                .iter()
                .map(|job| job.tensors[0].shape().dims()[1..].to_vec())
                .collect()
        }

        async fn all_batches(jobs: Vec<Job>, delay: Duration) -> Vec<Vec<Job>> {
            let (tx, rx) = mpsc::channel(jobs.len());
            let (out, mut batches) = mpsc::channel(1);
            for job in jobs {
                tx.try_send(job).unwrap();
            }
            drop(tx);
            let task = tokio::spawn(batcher(rx, out, delay, 8));
            let all = timeout(LIMIT, async {
                let mut all = Vec::new();
                while let Some(batch) = batches.recv().await {
                    all.push(batch);
                }
                all
            })
            .await
            .unwrap();
            timeout(LIMIT, task).await.unwrap().unwrap();
            all
        }

        #[tokio::test]
        async fn jobs_with_the_same_item_dims_share_a_batch_whatever_their_rows() {
            let jobs = vec![
                job_with(&[&[1, 3]]),
                job_with(&[&[2, 3]]),
                job_with(&[&[1, 3]]),
            ];

            let batches = all_batches(jobs, Duration::from_secs(30)).await;

            assert_eq!(batches.len(), 1);
            assert_eq!(item_dims_of(&batches[0]), vec![vec![3]; 3]);
        }

        #[tokio::test]
        async fn a_job_with_other_item_dims_closes_the_batch_without_waiting() {
            let (tx, rx) = mpsc::channel(3);
            let (out, mut batches) = mpsc::channel(1);
            for dims in [[1, 3], [1, 3], [1, 4]] {
                tx.try_send(job_with(&[&dims])).unwrap();
            }
            let task = tokio::spawn(batcher(rx, out, Duration::from_secs(30), 8));

            let first = timeout(LIMIT, batches.recv()).await.unwrap().unwrap();

            assert_eq!(item_dims_of(&first), vec![vec![3], vec![3]]);
            drop(tx);
            let second = timeout(LIMIT, batches.recv()).await.unwrap().unwrap();
            assert_eq!(item_dims_of(&second), vec![vec![4]]);
            timeout(LIMIT, task).await.unwrap().unwrap();
        }

        #[tokio::test]
        async fn interleaved_shapes_are_grouped() {
            let jobs = vec![
                job_with(&[&[1, 3]]),
                job_with(&[&[1, 4]]),
                job_with(&[&[1, 3]]),
                job_with(&[&[1, 4]]),
            ];

            let batches = all_batches(jobs, Duration::from_secs(30)).await;

            let dims: Vec<_> = batches.iter().map(|batch| item_dims_of(batch)).collect();
            assert_eq!(dims, vec![vec![vec![3]; 2], vec![vec![4]; 2]]);
        }

        #[tokio::test]
        async fn a_job_that_does_not_fit_seals_its_batch_and_opens_the_next() {
            let jobs = vec![job_with(&[&[6, 3]]), job_with(&[&[3, 3]])];

            let batches = all_batches(jobs, Duration::from_secs(30)).await;

            let rows: Vec<Vec<usize>> = batches
                .iter()
                .map(|batch| batch.iter().map(|job| job.batch_size).collect())
                .collect();
            assert_eq!(rows, vec![vec![6], vec![3]]);
        }

        #[tokio::test]
        async fn on_shutdown_every_pending_batch_goes_out_oldest_first() {
            let jobs = vec![
                job_with(&[&[1, 5]]),
                job_with(&[&[1, 3]]),
                job_with(&[&[1, 4]]),
                job_with(&[&[1, 3]]),
            ];

            let batches = all_batches(jobs, Duration::from_secs(30)).await;

            let dims: Vec<_> = batches.iter().map(|batch| item_dims_of(batch)).collect();
            assert_eq!(dims, vec![vec![vec![5]], vec![vec![3]; 2], vec![vec![4]]]);
        }

        // B3 (sealed batches before expired ones) starved a rare shape behind a stream of
        // full batches of another shape: the expired one must go first.
        #[tokio::test]
        async fn an_expired_batch_goes_before_a_sealed_one() {
            let delay = Duration::from_millis(20);
            let mut h = Harness::new(4, 2, delay);
            h.jobs.try_send(job_with(&[&[1, 4]])).unwrap();
            sleep(delay * 3).await;
            h.jobs.try_send(job_with(&[&[1, 3]])).unwrap();
            h.jobs.try_send(job_with(&[&[1, 3]])).unwrap();

            h.ready.send(()).await.unwrap();

            assert_eq!(item_dims_of(&h.next().await), vec![vec![4]]);
            h.stop().await;
        }

        #[tokio::test]
        async fn a_change_on_any_input_cuts() {
            let jobs = vec![job_with(&[&[1, 3], &[1, 2]]), job_with(&[&[1, 3], &[1, 5]])];

            let batches = all_batches(jobs, Duration::from_secs(30)).await;

            assert_eq!(batches.iter().map(Vec::len).collect::<Vec<_>>(), vec![1, 1]);
        }

        #[tokio::test]
        async fn an_empty_item_dim_is_compared_like_any_other() {
            let jobs = vec![job_with(&[&[1, 3, 0]]), job_with(&[&[2, 3, 0]])];

            let batches = all_batches(jobs, Duration::from_secs(30)).await;

            assert_eq!(batches.len(), 1);
            assert_eq!(item_dims_of(&batches[0]), vec![vec![3, 0]; 2]);
        }

        #[tokio::test]
        async fn closed_output_stops_batcher_on_send() {
            let (tx, rx) = mpsc::channel(1);
            let (out, batches) = mpsc::channel(1);
            drop(batches);
            let (request, reply) = job(1.0);
            tx.try_send(request).unwrap();
            let task = tokio::spawn(batcher(rx, out, Duration::from_secs(30), 1));
            timeout(LIMIT, task).await.unwrap().unwrap();
            assert!(tx.is_closed());
            assert!(reply.await.is_err());
        }

        #[tokio::test]
        async fn no_readiness_leaves_jobs_in_front_queue() {
            let mut h = Harness::new(4, 2, Duration::from_millis(10));
            for value in 0..4 {
                h.jobs.try_send(job(value as f32).0).unwrap();
            }
            assert!(timeout(QUIET, h.batches.recv()).await.is_err());
            assert_eq!(h.jobs.capacity(), 0, "jobs were taken without readiness");
            h.stop().await;
        }

        async fn batch_sizes_after_a_busy_worker(delay: Option<Duration>) -> Vec<usize> {
            let mut h = Harness::new(8, 8, delay);
            h.ready.send(()).await.unwrap();
            h.jobs.send(job(0.0).0).await.unwrap();
            let mut sizes = vec![h.next().await.len()];
            for value in 1..4 {
                h.jobs.send(job(value as f32).0).await.unwrap();
            }
            while sizes.iter().sum::<usize>() < 4 {
                h.ready.send(()).await.unwrap();
                sizes.push(h.next().await.len());
            }
            h.stop().await;
            sizes
        }

        #[tokio::test]
        async fn without_dynamic_batching_queued_jobs_run_one_per_batch() {
            assert_eq!(batch_sizes_after_a_busy_worker(None).await, [1, 1, 1, 1]);
        }

        #[tokio::test]
        async fn dynamic_batching_with_zero_delay_merges_queued_jobs() {
            assert_eq!(
                batch_sizes_after_a_busy_worker(Some(Duration::ZERO)).await,
                [1, 3]
            );
        }

        #[tokio::test]
        async fn one_readiness_message_permits_only_one_batch() {
            let mut h = Harness::new(6, 2, Duration::from_millis(10));
            for value in 0..6 {
                h.jobs.try_send(job(value as f32).0).unwrap();
            }
            h.ready.send(()).await.unwrap();
            assert_eq!(h.next().await.len(), 2);
            assert!(timeout(QUIET, h.batches.recv()).await.is_err());
            h.stop().await;
        }

        #[tokio::test]
        async fn one_batch_outside_queue_plus_exactly_one_hundred_waiting() {
            let mut h = Harness::new(100, 32, Duration::from_millis(10));
            for value in 0..32 {
                h.jobs.try_send(job(value as f32).0).unwrap();
            }
            h.ready.send(()).await.unwrap();
            let active_batch = h.next().await;
            assert_eq!(active_batch.len(), 32);
            for value in 32..132 {
                h.jobs.try_send(job(value as f32).0).unwrap();
            }
            assert!(timeout(QUIET, h.batches.recv()).await.is_err());
            assert_eq!(h.jobs.capacity(), 0);
            assert!(matches!(
                h.jobs.try_send(job(132.0).0),
                Err(mpsc::error::TrySendError::Full(_))
            ));
            h.stop().await;
        }

        #[tokio::test]
        async fn next_readiness_releases_next_jobs_in_order() {
            let mut h = Harness::new(4, 2, Duration::from_secs(30));
            for value in 0..4 {
                h.jobs.try_send(job(value as f32).0).unwrap();
            }
            h.ready.send(()).await.unwrap();
            let first = h.next().await;
            h.ready.send(()).await.unwrap();
            let second = h.next().await;
            let values: Vec<_> = first
                .into_iter()
                .chain(second)
                .map(|j| j.tensors[0].f32s().next().unwrap())
                .collect();
            assert_eq!(values, vec![0.0, 1.0, 2.0, 3.0]);
            h.stop().await;
        }

        #[tokio::test]
        async fn batching_delay_counts_from_first_job_admission() {
            // the delay is measured from the first job's admission, so a job that
            // already waited a full delay for permission is not held a second time.
            let delay = Duration::from_millis(100);
            let mut h = Harness::new(2, 2, delay);
            h.jobs.try_send(job(1.0).0).unwrap();
            // Let a full batching delay pass while the request is still unauthorized.
            assert!(timeout(delay * 2, h.batches.recv()).await.is_err());
            let authorized = Instant::now();
            h.ready.send(()).await.unwrap();
            let batch = h.next().await;
            assert!(
                authorized.elapsed() < delay / 2,
                "an old job waited a second full delay after permission"
            );
            assert_eq!(batch.len(), 1);
            h.stop().await;
        }

        #[tokio::test]
        async fn closed_readiness_exits_without_consuming_queued_work() {
            let mut h = Harness::new(1, 1, Duration::from_millis(10));
            let (request, reply) = job(1.0);
            h.jobs.try_send(request).unwrap();
            drop(h.ready);
            timeout(LIMIT, h.task).await.unwrap().unwrap();
            assert!(h.jobs.is_closed());
            assert!(h.batches.recv().await.is_none());
            assert!(reply.await.is_err());
        }
    }

    mod gpu_worker {
        use super::*;
        use crate::backend::{Immediate, RunBatch};

        const SKIP_LIMIT: Duration = Duration::from_secs(1);

        fn cancelled_jobs() -> Vec<Job> {
            (0..256)
                .map(|value| {
                    let (request, reply) = job(value as f32);
                    drop(reply);
                    request
                })
                .collect()
        }

        struct Counting {
            calls: usize,
        }

        impl RunBatch for Counting {
            fn run(
                &mut self,
                inputs: Vec<Vec<Tensor>>,
                _rows: &[usize],
            ) -> Result<Vec<InferenceOutput>, String> {
                let inputs = only(inputs);
                self.calls += 1;
                let add = self.calls as f32;
                Ok(inputs
                    .into_iter()
                    .map(|t| InferenceOutput::from_f32s(vec![t.f32s().map(|v| v + add).collect()]))
                    .collect())
            }
        }

        #[tokio::test]
        async fn worker_routes_distinct_outputs_to_their_callers() {
            let (tx, rx) = mpsc::channel(1);
            let (ready_tx, mut ready_rx) = mpsc::channel(1);
            tokio::spawn(async move { while ready_rx.recv().await.is_some() {} });
            let worker = std::thread::spawn(move || fake_gpu_worker(rx, ready_tx));
            let mut requests = Vec::new();
            let mut replies = Vec::new();
            for value in [11.0, 22.0, 33.0] {
                let (request, reply) = job(value);
                requests.push(request);
                replies.push((value, reply));
            }
            tx.send(requests).await.unwrap();
            drop(tx);
            // Receive in reverse order to check each reply's identity independently.
            for (value, reply) in replies.into_iter().rev() {
                assert_eq!(
                    timeout(LIMIT, reply).await.unwrap().unwrap().unwrap(),
                    InferenceOutput::from_f32s(vec![vec![value]])
                );
            }
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn worker_announces_readiness_once_before_first_batch() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || fake_gpu_worker(input, ready));
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
            assert!(timeout(QUIET, signals.recv()).await.is_err());
            drop(batches);
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn next_readiness_means_previous_replies_have_been_sent() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || fake_gpu_worker(input, ready));
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
            let mut batch = Vec::new();
            let mut replies = Vec::new();
            for value in 0..32 {
                let (request, reply) = job(value as f32);
                batch.push(request);
                replies.push((value as f32, reply));
            }
            batches.send(batch).await.unwrap();
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
            // Readiness must follow the replies, not merely reception of the batch.
            for (value, mut reply) in replies {
                assert_eq!(
                    reply
                        .try_recv()
                        .expect("worker signalled before replying")
                        .unwrap(),
                    InferenceOutput::from_f32s(vec![vec![value]])
                );
            }
            drop(batches);
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn worker_exits_normally_when_readiness_receiver_is_gone() {
            let (_batches, input) = mpsc::channel(1);
            let (ready, signals) = mpsc::channel(1);
            drop(signals);
            let worker = std::thread::spawn(move || fake_gpu_worker(input, ready));
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn mixed_expired_and_live_jobs_skip_compute_and_keep_reply_identity() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || fake_gpu_worker(input, ready));
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
            let mut batch = Vec::new();
            let mut expired_replies = Vec::new();
            for value in 0..256 {
                let (request, reply) = expired_job(value as f32);
                batch.push(request);
                expired_replies.push(reply);
            }
            let (first, first_reply) = job(1001.0);
            let (second, second_reply) = job(2002.0);
            batch.insert(17, first);
            batch.insert(199, second);
            batches.send(batch).await.unwrap();
            drop(batches);
            timeout(SKIP_LIMIT, async {
                for reply in expired_replies {
                    assert_expiry(reply.await.expect("expired caller got no result"));
                }
                assert_eq!(
                    first_reply.await.unwrap().unwrap(),
                    InferenceOutput::from_f32s(vec![vec![1001.0]])
                );
                assert_eq!(
                    second_reply.await.unwrap().unwrap(),
                    InferenceOutput::from_f32s(vec![vec![2002.0]])
                );
            })
            .await
            .expect("expired inputs still consumed model time");
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn fully_expired_batch_replies_without_spending_model_time() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || fake_gpu_worker(input, ready));
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
            let mut batch = Vec::new();
            let mut replies = Vec::new();
            for value in 0..256 {
                let (request, reply) = expired_job(value as f32);
                batch.push(request);
                replies.push(reply);
            }
            batches.send(batch).await.unwrap();
            assert_eq!(
                timeout(SKIP_LIMIT, signals.recv())
                    .await
                    .expect("expired batch delayed readiness"),
                Some(())
            );
            for mut reply in replies {
                assert_expiry(
                    reply
                        .try_recv()
                        .expect("expiry must be reported before readiness"),
                );
            }
            drop(batches);
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn cancelled_jobs_do_not_add_compute_cost_or_shift_live_replies() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || fake_gpu_worker(input, ready));
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));

            let mut batch = cancelled_jobs();
            let (first, first_reply) = job(1001.0);
            let (second, second_reply) = job(2002.0);
            batch.insert(17, first);
            batch.insert(199, second);
            batches.send(batch).await.unwrap();
            timeout(SKIP_LIMIT, async {
                assert_eq!(
                    first_reply.await.unwrap().unwrap(),
                    InferenceOutput::from_f32s(vec![vec![1001.0]])
                );
                assert_eq!(
                    second_reply.await.unwrap().unwrap(),
                    InferenceOutput::from_f32s(vec![vec![2002.0]])
                );
            })
            .await
            .expect("cancelled inputs still consumed model time");

            drop(batches);
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn fully_cancelled_batch_quickly_yields_readiness_for_live_work() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || fake_gpu_worker(input, ready));
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
            batches.send(cancelled_jobs()).await.unwrap();
            assert_eq!(
                timeout(SKIP_LIMIT, signals.recv())
                    .await
                    .expect("cancelled batch delayed the next readiness signal"),
                Some(())
            );

            let (request, reply) = job(42.0);
            batches.send(vec![request]).await.unwrap();
            assert_eq!(
                timeout(SKIP_LIMIT, reply).await.unwrap().unwrap().unwrap(),
                InferenceOutput::from_f32s(vec![vec![42.0]])
            );
            drop(batches);
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn worker_runs_a_struct_backend_and_keeps_its_state() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || {
                gpu_worker(
                    std::sync::Arc::new(std::sync::Mutex::new(input)),
                    ready,
                    Immediate::new(Counting { calls: 0 }),
                )
            });

            for call in 1..=3 {
                assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
                let mut replies = Vec::new();
                let mut jobs = Vec::new();
                for value in 0..2 {
                    let (request, reply) = job(value as f32);
                    jobs.push(request);
                    replies.push(reply);
                }
                batches.send(jobs).await.unwrap();
                for (value, reply) in replies.into_iter().enumerate() {
                    let out = timeout(LIMIT, reply).await.unwrap().unwrap().unwrap();
                    assert_eq!(
                        out,
                        InferenceOutput::from_f32s(vec![vec![value as f32 + call as f32]]),
                        "batch {call}, job {value}"
                    );
                }
            }
            drop(batches);
            worker.join().unwrap();
        }

        #[tokio::test]
        async fn batch_failure_reaches_every_client_and_next_batch_can_succeed() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || {
                let mut calls = 0;
                gpu_worker(
                    std::sync::Arc::new(std::sync::Mutex::new(input)),
                    ready,
                    Immediate::new(|inputs: Vec<Vec<Tensor>>, _rows: &[usize]| {
                        let inputs = only(inputs);
                        calls += 1;
                        if calls == 1 {
                            Err("model execution failed".to_string())
                        } else {
                            Ok(inputs
                                .into_iter()
                                .map(|tensor| {
                                    InferenceOutput::from_f32s(vec![
                                        tensor.f32s().map(|value| value + 100.0).collect(),
                                    ])
                                })
                                .collect())
                        }
                    }),
                );
                assert_eq!(calls, 2);
            });

            for should_fail in [true, false] {
                assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
                let mut jobs = Vec::new();
                let mut replies = Vec::new();
                for value in 0..3 {
                    let (request, reply) = job(value as f32);
                    jobs.push(request);
                    replies.push(reply);
                }
                batches.send(jobs).await.unwrap();
                for (value, reply) in replies.into_iter().enumerate() {
                    let result = timeout(LIMIT, reply)
                        .await
                        .expect("client left waiting")
                        .expect("worker dropped reply without sending a result");
                    if should_fail {
                        assert_eq!(result, Err("model execution failed".to_string()));
                    } else {
                        assert_eq!(
                            result,
                            Ok(InferenceOutput::from_f32s(vec![vec![value as f32 + 100.0]]))
                        );
                    }
                }
            }
            drop(batches);
            while timeout(LIMIT, signals.recv()).await.unwrap().is_some() {}
            worker.join().expect("worker panicked");
        }
    }

    mod pipeline {
        use super::*;

        struct Recorder(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

        impl<S> tracing_subscriber::Layer<S> for Recorder
        where
            S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
        {
            fn on_new_span(
                &self,
                attrs: &tracing::span::Attributes<'_>,
                id: &tracing::span::Id,
                ctx: tracing_subscriber::layer::Context<'_, S>,
            ) {
                let parent = ctx.span(id).unwrap().parent().map(|p| p.name());
                let entry = format!(
                    "opened {} in {}",
                    attrs.metadata().name(),
                    parent.unwrap_or("-")
                );
                self.0.lock().unwrap().push(entry);
            }

            fn on_close(
                &self,
                id: tracing::span::Id,
                ctx: tracing_subscriber::layer::Context<'_, S>,
            ) {
                let entry = format!("closed {}", ctx.span(&id).unwrap().name());
                self.0.lock().unwrap().push(entry);
            }
        }

        #[tokio::test]
        async fn a_request_records_queue_wait_then_batch_then_compute_under_its_span() {
            use tracing_subscriber::layer::SubscriberExt as _;
            let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let dispatch = tracing::Dispatch::new(
                tracing_subscriber::registry().with(Recorder(events.clone())),
            );
            let _guard = tracing::dispatcher::set_default(&dispatch);
            // Tracing remembers, per span, whether anyone listens. With one subscriber it asks
            // only the first thread to create that span. If that is another test's thread, the
            // answer is "no one" and our spans vanish. A second subscriber makes it ask all.
            let _second = tracing::Dispatch::new(tracing_subscriber::registry());

            let (jobs, input) = JobQueue::new(1);
            let (output, batches) = mpsc::channel(1);
            let (ready, signals) = mpsc::channel(1);
            let batcher_dispatch = dispatch.clone();
            let task = tokio::task::spawn_blocking(move || {
                let _guard = tracing::dispatcher::set_default(&batcher_dispatch);
                batcher(input, signals, output, Some(Duration::ZERO), || 1)
            });
            let worker = std::thread::spawn(move || {
                let _guard = tracing::dispatcher::set_default(&dispatch);
                fake_gpu_worker(batches, ready)
            });

            use tracing::Instrument as _;
            submit(
                &jobs,
                vec![Tensor::from_f32(&[1.0], vec![1, 1])],
                1,
                Some(Duration::from_millis(500)),
            )
            .instrument(tracing::info_span!("infer"))
            .await
            .unwrap();
            drop(jobs);
            timeout(LIMIT, task).await.unwrap().unwrap();
            join_worker(worker).await;

            assert_eq!(
                *events.lock().unwrap(),
                [
                    "opened infer in -",
                    "opened queue_wait in infer",
                    "opened batch in infer",
                    "closed queue_wait",
                    "opened compute in infer",
                    "closed batch",
                    "closed compute",
                    "closed infer",
                ]
            );
        }

        #[tokio::test]
        async fn real_handshake_drains_multiple_batches_and_routes_every_reply() {
            let (jobs, input) = mpsc::channel(7);
            let (output, batches) = mpsc::channel(1);
            let (ready, signals) = mpsc::channel(1);
            let mut replies = Vec::new();
            for value in 0..7 {
                let (request, reply) = job(value as f32);
                jobs.try_send(request).unwrap();
                replies.push((value as f32, reply));
            }
            drop(jobs);
            let task = tokio::task::spawn_blocking(move || {
                batcher(
                    input,
                    signals,
                    output,
                    Some(Duration::from_millis(10)),
                    || 3,
                )
            });
            let worker = std::thread::spawn(move || fake_gpu_worker(batches, ready));
            for (value, reply) in replies {
                assert_eq!(
                    timeout(LIMIT, reply).await.unwrap().unwrap().unwrap(),
                    InferenceOutput::from_f32s(vec![vec![value]])
                );
            }
            timeout(LIMIT, task).await.unwrap().unwrap();
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn request_can_expire_while_waiting_for_worker_readiness() {
            let (jobs, input) = mpsc::channel(1);
            let (output, batches) = mpsc::channel(1);
            let (ready, signals) = mpsc::channel(1);
            let (mut request, reply) = job(7.0);
            request.deadline = Some(std::time::Instant::now() + Duration::from_millis(50));
            jobs.try_send(request).unwrap();
            drop(jobs);
            let task = tokio::task::spawn_blocking(move || {
                batcher(
                    input,
                    signals,
                    output,
                    Some(Duration::from_millis(10)),
                    || 1,
                )
            });
            // No worker exists yet, so the job stays in the front queue past its deadline.
            sleep(Duration::from_millis(100)).await;
            let worker = std::thread::spawn(move || fake_gpu_worker(batches, ready));
            let result = timeout(LIMIT, reply)
                .await
                .unwrap()
                .expect("queued expiry must send an error");
            timeout(LIMIT, task).await.unwrap().unwrap();
            join_worker(worker).await;
            assert_expiry(result);
        }

        #[tokio::test]
        async fn shutdown_drains_cancelled_expired_and_live_batches() {
            let mut requests = Vec::new();
            for value in 0..3 {
                let (request, reply) = job(value as f32);
                drop(reply);
                requests.push(request);
            }
            let mut expired_replies = Vec::new();
            for value in 3..6 {
                let (request, reply) = expired_job(value as f32);
                requests.push(request);
                expired_replies.push(reply);
            }
            let mut live_replies = Vec::new();
            for value in 6..11 {
                let (request, reply) = job(value as f32);
                requests.push(request);
                live_replies.push((value as f32, reply));
            }
            let (jobs, input) = mpsc::channel(requests.len());
            let (output, batches) = mpsc::channel(1);
            let (ready, signals) = mpsc::channel(1);
            for request in requests {
                jobs.try_send(request).unwrap();
            }
            drop(jobs);
            // A long collection delay ensures closure, not a timer, flushes the tail.
            let task = tokio::task::spawn_blocking(move || {
                batcher(input, signals, output, Some(Duration::from_secs(30)), || 3)
            });
            let worker = std::thread::spawn(move || fake_gpu_worker(batches, ready));

            timeout(LIMIT, task)
                .await
                .expect("batcher did not drain")
                .unwrap();

            join_worker(worker).await;
            for reply in expired_replies {
                assert_expiry(reply.await.unwrap());
            }
            for (value, reply) in live_replies {
                assert_eq!(
                    reply.await.unwrap().unwrap(),
                    InferenceOutput::from_f32s(vec![vec![value]])
                );
            }
        }
    }

    mod submit {
        use super::{InferError, InferenceOutput, JobQueue, Tensor, submit};

        #[tokio::test]
        async fn hands_the_tensor_to_the_worker_and_returns_its_reply() {
            let (job_tx, mut jobs) = JobQueue::new(1);
            tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                let doubled = job.tensors[0].f32s().map(|v| v * 2.0).collect();
                job.reply
                    .send(Ok(InferenceOutput::from_f32s(vec![doubled])))
                    .unwrap();
            });

            let result = submit(
                &job_tx,
                vec![Tensor::from_f32(&[1.0, 2.0], vec![1, 2])],
                1,
                Some(std::time::Duration::from_millis(500)),
            )
            .await;

            assert_eq!(
                result.unwrap(),
                InferenceOutput::from_f32s(vec![vec![2.0, 4.0]])
            );
        }

        // Paused: the timeout would otherwise wait out the real 500 ms deadline.
        #[tokio::test(start_paused = true)]
        async fn a_timeout_drops_the_reply_receiver() {
            let (job_tx, mut jobs) = JobQueue::new(1);
            let worker = tokio::spawn(async move { jobs.recv().await.unwrap() });

            let result = submit(
                &job_tx,
                vec![Tensor::from_f32(&[1.0], vec![1, 1])],
                1,
                Some(std::time::Duration::from_millis(500)),
            )
            .await;

            let job = worker.await.unwrap();
            assert!(matches!(result, Err(InferError::Timeout)), "{result:?}");
            assert!(
                job.reply.is_closed(),
                "the worker cannot tell the caller left"
            );
        }

        // Paused: the worker answers long after the old 500 ms deadline without real waiting.
        #[tokio::test(start_paused = true)]
        async fn without_a_timeout_it_waits_for_the_reply() {
            let (job_tx, mut jobs) = JobQueue::new(1);
            tokio::spawn(async move {
                let job = jobs.recv().await.unwrap();
                assert_eq!(job.deadline, None);
                tokio::time::sleep(std::time::Duration::from_secs(60)).await;
                let _ = job.reply.send(Ok(InferenceOutput::from_f32s(vec![])));
            });

            let result = submit(&job_tx, vec![Tensor::from_f32(&[1.0], vec![1, 1])], 1, None).await;

            assert!(result.is_ok(), "{result:?}");
        }
    }

    #[test]
    fn a_job_without_a_deadline_never_expires() {
        let (mut request, _reply) = job(1.0);
        request.deadline = None;

        assert_eq!(live_jobs(vec![request]).len(), 1);
    }
}
