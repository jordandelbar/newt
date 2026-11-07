use tokio::sync::{mpsc, oneshot, oneshot::Sender};

use crate::{backend::ModelInstance, metrics::METRICS};

pub(crate) type Tensor = Vec<f32>;
pub(crate) type Error = String;
type Batch = Vec<Job>;

#[derive(Debug, thiserror::Error)]
pub(crate) enum InferError {
    #[error("{0}")]
    BadRequest(String),
    #[error("unknown model: {0}")]
    UnknownModel(String),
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

pub struct Job {
    pub reply: Sender<Result<Tensor, Error>>,
    pub tensor: Tensor,
    pub deadline: std::time::Instant,
    pub admission_timestamp: std::time::Instant,
}

impl Job {
    fn new(
        reply_tx: oneshot::Sender<Result<Tensor, Error>>,
        tensor: Tensor,
        deadline: std::time::Instant,
    ) -> Self {
        let admission_timestamp = std::time::Instant::now();
        Self {
            reply: reply_tx,
            tensor,
            deadline,
            admission_timestamp,
        }
    }
}

pub async fn batcher(
    mut job_rx: mpsc::Receiver<Job>,
    mut ready_rx: mpsc::Receiver<()>,
    batch_tx: mpsc::Sender<Batch>,
    delay: std::time::Duration,
    batch_size: usize,
) {
    loop {
        if ready_rx.recv().await.is_none() {
            return;
        };
        let (mut batch, deadline) = match job_rx.recv().await {
            Some(job) => {
                let deadline = job.admission_timestamp + delay;
                (vec![job], deadline)
            }
            None => return,
        };

        while batch.len() < batch_size {
            match tokio::time::timeout_at(deadline.into(), job_rx.recv()).await {
                Ok(Some(job)) => batch.push(job),
                Ok(None) => {
                    let _ = batch_tx.send(batch).await;
                    return;
                }
                Err(_) => break,
            };
        }

        if batch_tx.send(batch).await.is_err() {
            return;
        };
    }
}

pub fn gpu_worker(
    batch_rx: std::sync::Arc<std::sync::Mutex<mpsc::Receiver<Batch>>>,
    ready_tx: mpsc::Sender<()>,
    mut instance: impl ModelInstance,
) {
    loop {
        if ready_tx.blocking_send(()).is_err() {
            return;
        };
        let mut batch = match batch_rx.lock().unwrap().blocking_recv() {
            Some(batch) => batch,
            None => return,
        };
        batch = batch
            .into_iter()
            .filter_map(|job| {
                if job.reply.is_closed() {
                    METRICS
                        .skipped_jobs
                        .get_or_create(&vec![("reason".to_string(), "cancelled".to_string())])
                        .inc();
                    return None;
                }

                if std::time::Instant::now() >= job.deadline {
                    METRICS
                        .skipped_jobs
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
            .collect();
        if batch.is_empty() {
            continue;
        }
        METRICS.batch_size.observe(batch.len() as f64);
        let (inputs, replies): (Vec<Tensor>, Vec<_>) =
            batch.into_iter().map(|job| (job.tensor, job.reply)).unzip();
        let start = std::time::Instant::now();
        let result = instance.infer(inputs);
        METRICS.compute.observe(start.elapsed().as_secs_f64());
        match result {
            Ok(outputs) => {
                for (reply, output) in replies.into_iter().zip(outputs) {
                    let _ = reply.send(Ok(output));
                }
            }
            Err(error) => {
                for reply in replies {
                    let _ = reply.send(Err(error.clone()));
                }
            }
        }
    }
}

pub(crate) async fn submit(
    job_tx: &mpsc::Sender<Job>,
    tensor: Tensor,
) -> Result<Tensor, InferError> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
    let (sender, receiver) = oneshot::channel();
    let job = Job::new(sender, tensor, deadline);
    match job_tx.try_send(job) {
        Ok(()) => {}
        Err(mpsc::error::TrySendError::Full(_)) => return Err(InferError::QueueFull),
        Err(mpsc::error::TrySendError::Closed(_)) => return Err(InferError::WorkerUnavailable),
    };
    let reply = tokio::time::timeout_at(deadline.into(), receiver)
        .await
        .map_err(|_| InferError::Timeout)?;
    match reply {
        Ok(Ok(output)) => Ok(output),
        Ok(Err(error)) => Err(InferError::Worker(error)),
        Err(_) => Err(InferError::WorkerUnavailable),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_gpu_worker(input: mpsc::Receiver<Batch>, ready: mpsc::Sender<()>) {
        super::gpu_worker(
            std::sync::Arc::new(std::sync::Mutex::new(input)),
            ready,
            |inputs: Vec<Vec<f32>>| {
                std::thread::sleep(std::time::Duration::from_millis(
                    10 + 10 * inputs.len() as u64,
                ));
                Ok(inputs)
            },
        );
    }

    mod batcher_core {
        use super::batcher as server_batcher;
        use super::fake_gpu_worker as gpu_worker;
        use super::*;

        use std::time::Duration;
        use tokio::sync::{mpsc, oneshot};
        use tokio::time::{Instant, sleep, sleep_until, timeout};

        type Reply = oneshot::Receiver<Result<Vec<f32>, String>>;

        fn job(value: f32) -> (Job, Reply) {
            let (reply, receiver) = oneshot::channel();
            (
                Job {
                    tensor: vec![value],
                    reply,
                    deadline: std::time::Instant::now() + Duration::from_secs(30),
                    admission_timestamp: std::time::Instant::now(),
                },
                receiver,
            )
        }

        const LIMIT: Duration = Duration::from_secs(3);

        async fn batcher(
            input: mpsc::Receiver<Job>,
            output: mpsc::Sender<Vec<Job>>,
            delay: Duration,
            size: usize,
        ) {
            let (ready_tx, ready_rx) = mpsc::channel(1);
            let readiness = tokio::spawn(async move { while ready_tx.send(()).await.is_ok() {} });
            server_batcher(input, ready_rx, output, delay, size).await;
            readiness.await.unwrap();
        }

        fn start_worker(input: mpsc::Receiver<Vec<Job>>) -> std::thread::JoinHandle<()> {
            let (ready_tx, mut ready_rx) = mpsc::channel(1);
            tokio::spawn(async move { while ready_rx.recv().await.is_some() {} });
            std::thread::spawn(move || gpu_worker(input, ready_tx))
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
            assert_eq!(batch[0].tensor, vec![7.0]);
            drop(tx);
            timeout(LIMIT, task).await.unwrap().unwrap();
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
            assert!(
                timeout(Duration::from_millis(100), batches.recv())
                    .await
                    .is_err()
            );
            tx.try_send(job(3.0).0).unwrap();
            let batch = timeout(LIMIT, batches.recv()).await.unwrap().unwrap();
            assert_eq!(batch.len(), 1);
            assert_eq!(batch[0].tensor, vec![3.0]);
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
                    values.extend(batch.into_iter().map(|job| job.tensor[0]));
                }
                (sizes, values)
            })
            .await
            .unwrap();
            assert_eq!(sizes, vec![3, 3, 2]);
            assert_eq!(values, (0..8).map(|n| n as f32).collect::<Vec<_>>());
            timeout(LIMIT, task).await.unwrap().unwrap();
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
        async fn worker_routes_distinct_outputs_to_their_callers() {
            let (tx, rx) = mpsc::channel(1);
            let worker = start_worker(rx);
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
                    vec![value]
                );
            }
            timeout(LIMIT, async {
                while !worker.is_finished() {
                    sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap();
            worker.join().unwrap();
        }

        #[tokio::test]
        async fn bounded_admission_rejects_excess_and_completes_accepted_jobs() {
            let (tx, rx) = mpsc::channel(3);
            let (out, batches) = mpsc::channel(1);
            let mut replies = Vec::new();
            // Fill before starting consumers so the admission outcome is deterministic.
            for value in 0..3 {
                let (request, reply) = job(value as f32);
                tx.try_send(request).unwrap();
                replies.push((value as f32, reply));
            }
            let (excess, rejected_reply) = job(99.0);
            let rejected = tx.try_send(excess);
            assert!(matches!(rejected, Err(mpsc::error::TrySendError::Full(_))));
            drop(rejected);
            assert!(rejected_reply.await.is_err());
            drop(tx);
            let task = tokio::spawn(batcher(rx, out, Duration::from_millis(10), 2));
            let worker = start_worker(batches);
            for (value, reply) in replies {
                assert_eq!(
                    timeout(LIMIT, reply).await.unwrap().unwrap().unwrap(),
                    vec![value]
                );
            }
            timeout(LIMIT, task).await.unwrap().unwrap();
            timeout(LIMIT, async {
                while !worker.is_finished() {
                    sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap();
            worker.join().unwrap();
        }
    }

    mod seal_batches_late {
        use super::fake_gpu_worker as gpu_worker;
        use super::*;

        use std::time::Duration;
        use tokio::sync::{mpsc, oneshot};
        use tokio::time::{Instant, sleep, timeout};

        const LIMIT: Duration = Duration::from_secs(3);
        const QUIET: Duration = Duration::from_millis(100);
        type Reply = oneshot::Receiver<Result<Vec<f32>, String>>;

        fn job(value: f32) -> (Job, Reply) {
            let (reply, rx) = oneshot::channel();
            (
                Job {
                    tensor: vec![value],
                    reply,
                    deadline: std::time::Instant::now() + Duration::from_secs(30),
                    admission_timestamp: std::time::Instant::now(),
                },
                rx,
            )
        }

        struct Harness {
            jobs: mpsc::Sender<Job>,
            ready: mpsc::Sender<()>,
            batches: mpsc::Receiver<Vec<Job>>,
            task: tokio::task::JoinHandle<()>,
        }

        impl Harness {
            fn new(capacity: usize, size: usize, delay: Duration) -> Self {
                let (jobs, input) = mpsc::channel(capacity);
                let (ready, signals) = mpsc::channel(1);
                let (output, batches) = mpsc::channel(1);
                let task = tokio::spawn(batcher(input, signals, output, delay, size));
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

        async fn join_worker(worker: std::thread::JoinHandle<()>) {
            timeout(LIMIT, async {
                while !worker.is_finished() {
                    sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("worker did not exit after channel closure");
            worker.join().expect("worker panicked instead of exiting");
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

        #[tokio::test]
        async fn one_readiness_message_permits_only_one_batch() {
            let mut h = Harness::new(6, 2, Duration::from_millis(10));
            for value in 0..6 {
                h.jobs.try_send(job(value as f32).0).unwrap();
            }
            h.ready.send(()).await.unwrap();
            assert_eq!(h.next().await.len(), 2);
            assert!(timeout(QUIET, h.batches.recv()).await.is_err());
            assert_eq!(h.jobs.capacity(), 2, "batcher prefetched another batch");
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
                .map(|j| j.tensor[0])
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

        #[tokio::test]
        async fn worker_announces_readiness_once_before_first_batch() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || gpu_worker(input, ready));
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
            assert!(timeout(QUIET, signals.recv()).await.is_err());
            drop(batches);
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn next_readiness_means_previous_replies_have_been_sent() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || gpu_worker(input, ready));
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
                    vec![value]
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
            let worker = std::thread::spawn(move || gpu_worker(input, ready));
            join_worker(worker).await;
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
            let task = tokio::spawn(batcher(
                input,
                signals,
                output,
                Duration::from_millis(10),
                3,
            ));
            let worker = std::thread::spawn(move || gpu_worker(batches, ready));
            for (value, reply) in replies {
                assert_eq!(
                    timeout(LIMIT, reply).await.unwrap().unwrap().unwrap(),
                    vec![value]
                );
            }
            timeout(LIMIT, task).await.unwrap().unwrap();
            join_worker(worker).await;
        }
    }

    mod cancellation_deadlines {
        use super::fake_gpu_worker as gpu_worker;
        use super::*;

        use std::time::Duration;
        use tokio::sync::{mpsc, oneshot};
        use tokio::time::{sleep, timeout};

        const LIMIT: Duration = Duration::from_secs(3);
        const SKIP_LIMIT: Duration = Duration::from_secs(1);
        type Reply = oneshot::Receiver<Result<Vec<f32>, String>>;

        fn job(value: f32) -> (Job, Reply) {
            let (reply, rx) = oneshot::channel();
            (
                Job {
                    tensor: vec![value],
                    reply,
                    deadline: std::time::Instant::now() + Duration::from_secs(30),
                    admission_timestamp: std::time::Instant::now(),
                },
                rx,
            )
        }

        fn cancelled_jobs() -> Vec<Job> {
            (0..256)
                .map(|value| {
                    let (request, reply) = job(value as f32);
                    drop(reply);
                    request
                })
                .collect()
        }

        async fn join_worker(worker: std::thread::JoinHandle<()>) {
            timeout(LIMIT, async {
                while !worker.is_finished() {
                    sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("worker did not stop");
            worker.join().expect("worker panicked");
        }

        fn assert_expiry(result: Result<Vec<f32>, String>) {
            let error = result
                .expect_err("expired request was processed")
                .to_lowercase();
            assert!(
                error.contains("deadline") || error.contains("expir"),
                "error should explain deadline expiry, got: {error}"
            );
        }

        #[tokio::test]
        async fn already_expired_job_receives_an_expiry_error() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || gpu_worker(input, ready));
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
            let (mut request, reply) = job(1.0);
            request.deadline = std::time::Instant::now() - Duration::from_secs(1);
            batches.send(vec![request]).await.unwrap();
            drop(batches);
            let result = timeout(LIMIT, reply)
                .await
                .unwrap()
                .expect("expiry must send a result, not drop the reply");
            join_worker(worker).await;
            assert_expiry(result);
        }

        #[tokio::test]
        async fn future_deadline_keeps_a_live_job_eligible() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || gpu_worker(input, ready));
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
            let (request, reply) = job(42.0);
            batches.send(vec![request]).await.unwrap();
            drop(batches);
            assert_eq!(
                timeout(LIMIT, reply).await.unwrap().unwrap().unwrap(),
                vec![42.0]
            );
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn mixed_expired_and_live_jobs_skip_compute_and_keep_reply_identity() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || gpu_worker(input, ready));
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
            let mut batch = Vec::new();
            let mut expired_replies = Vec::new();
            for value in 0..256 {
                let (mut request, reply) = job(value as f32);
                request.deadline = std::time::Instant::now() - Duration::from_secs(1);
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
                assert_eq!(first_reply.await.unwrap().unwrap(), vec![1001.0]);
                assert_eq!(second_reply.await.unwrap().unwrap(), vec![2002.0]);
            })
            .await
            .expect("expired inputs still consumed model time");
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn request_can_expire_while_waiting_for_worker_readiness() {
            let (jobs, input) = mpsc::channel(1);
            let (output, batches) = mpsc::channel(1);
            let (ready, signals) = mpsc::channel(1);
            let (mut request, reply) = job(7.0);
            request.deadline = std::time::Instant::now() + Duration::from_millis(50);
            jobs.try_send(request).unwrap();
            drop(jobs);
            let task = tokio::spawn(batcher(
                input,
                signals,
                output,
                Duration::from_millis(10),
                1,
            ));
            // No worker exists yet, so the job stays in the front queue past its deadline.
            sleep(Duration::from_millis(100)).await;
            let worker = std::thread::spawn(move || gpu_worker(batches, ready));
            let result = timeout(LIMIT, reply)
                .await
                .unwrap()
                .expect("queued expiry must send an error");
            timeout(LIMIT, task).await.unwrap().unwrap();
            join_worker(worker).await;
            assert_expiry(result);
        }

        #[tokio::test]
        async fn cancelled_jobs_do_not_add_compute_cost_or_shift_live_replies() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || gpu_worker(input, ready));
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));

            let mut batch = cancelled_jobs();
            let (first, first_reply) = job(1001.0);
            let (second, second_reply) = job(2002.0);
            batch.insert(17, first);
            batch.insert(199, second);
            batches.send(batch).await.unwrap();
            timeout(SKIP_LIMIT, async {
                assert_eq!(first_reply.await.unwrap().unwrap(), vec![1001.0]);
                assert_eq!(second_reply.await.unwrap().unwrap(), vec![2002.0]);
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
            let worker = std::thread::spawn(move || gpu_worker(input, ready));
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
                vec![42.0]
            );
            drop(batches);
            join_worker(worker).await;
        }

        async fn drain_pipeline(requests: Vec<Job>, batch_size: usize) {
            let (jobs, input) = mpsc::channel(requests.len().max(1));
            let (output, batches) = mpsc::channel(1);
            let (ready, signals) = mpsc::channel(1);
            for request in requests {
                jobs.try_send(request).unwrap();
            }
            drop(jobs);
            // A long collection delay ensures closure, not a timer, flushes the tail.
            let task = tokio::spawn(batcher(
                input,
                signals,
                output,
                Duration::from_secs(30),
                batch_size,
            ));
            let worker = std::thread::spawn(move || gpu_worker(batches, ready));
            timeout(LIMIT, task)
                .await
                .expect("batcher did not drain")
                .unwrap();
            join_worker(worker).await;
        }

        #[tokio::test]
        async fn empty_closed_pipeline_exits_both_workers() {
            drain_pipeline(Vec::new(), 32).await;
        }

        #[tokio::test]
        async fn closure_flushes_a_partial_batch_and_completes_every_reply() {
            let (first, first_reply) = job(11.0);
            let (second, second_reply) = job(22.0);
            drain_pipeline(vec![first, second], 32).await;
            assert_eq!(first_reply.await.unwrap().unwrap(), vec![11.0]);
            assert_eq!(second_reply.await.unwrap().unwrap(), vec![22.0]);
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
                let (mut request, reply) = job(value as f32);
                request.deadline = std::time::Instant::now() - Duration::from_secs(1);
                requests.push(request);
                expired_replies.push(reply);
            }
            let mut live_replies = Vec::new();
            for value in 6..11 {
                let (request, reply) = job(value as f32);
                requests.push(request);
                live_replies.push((value as f32, reply));
            }
            drain_pipeline(requests, 3).await;
            for reply in expired_replies {
                assert_expiry(reply.await.unwrap());
            }
            for (value, reply) in live_replies {
                assert_eq!(reply.await.unwrap().unwrap(), vec![value]);
            }
        }

        #[tokio::test]
        async fn fully_expired_batch_replies_without_spending_model_time() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || gpu_worker(input, ready));
            assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
            let mut batch = Vec::new();
            let mut replies = Vec::new();
            for value in 0..256 {
                let (mut request, reply) = job(value as f32);
                request.deadline = std::time::Instant::now() - Duration::from_secs(1);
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
    }

    mod worker_generic {
        use super::*;
        use crate::backend::ModelInstance;

        use std::time::{Duration, Instant};
        use tokio::sync::{mpsc, oneshot};
        use tokio::time::timeout;

        const LIMIT: Duration = Duration::from_secs(3);

        struct Counting {
            calls: usize,
        }

        impl ModelInstance for Counting {
            fn infer(&mut self, inputs: Vec<Vec<f32>>) -> Result<Vec<Vec<f32>>, String> {
                self.calls += 1;
                let add = self.calls as f32;
                Ok(inputs
                    .into_iter()
                    .map(|t| t.into_iter().map(|v| v + add).collect())
                    .collect())
            }
        }

        #[tokio::test]
        async fn worker_runs_a_struct_backend_and_keeps_its_state() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || {
                gpu_worker(
                    std::sync::Arc::new(std::sync::Mutex::new(input)),
                    ready,
                    Counting { calls: 0 },
                )
            });

            for call in 1..=3 {
                assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
                let mut replies = Vec::new();
                let mut jobs = Vec::new();
                for value in 0..2 {
                    let (reply, receiver) = oneshot::channel();
                    jobs.push(Job {
                        tensor: vec![value as f32],
                        reply,
                        deadline: Instant::now() + Duration::from_secs(30),
                        admission_timestamp: Instant::now(),
                    });
                    replies.push(receiver);
                }
                batches.send(jobs).await.unwrap();
                for (value, reply) in replies.into_iter().enumerate() {
                    let out = timeout(LIMIT, reply).await.unwrap().unwrap().unwrap();
                    assert_eq!(
                        out,
                        vec![value as f32 + call as f32],
                        "batch {call}, job {value}"
                    );
                }
            }
            drop(batches);
            worker.join().unwrap();
        }

        #[test]
        fn closures_and_structs_are_both_backends() {
            fn run(instance: &mut dyn ModelInstance) -> Vec<Vec<f32>> {
                instance.infer(vec![vec![1.0]]).unwrap()
            }
            let mut closure =
                |inputs: Vec<Vec<f32>>| -> Result<Vec<Vec<f32>>, String> { Ok(inputs) };
            assert_eq!(run(&mut closure), vec![vec![1.0]]);
            assert_eq!(run(&mut Counting { calls: 0 }), vec![vec![2.0]]);
        }
    }

    mod worker_inference {
        use super::*;

        use std::time::{Duration, Instant};
        use tokio::sync::{mpsc, oneshot};
        use tokio::time::timeout;

        const LIMIT: Duration = Duration::from_secs(3);

        #[tokio::test]
        async fn batch_failure_reaches_every_client_and_next_batch_can_succeed() {
            let (batches, input) = mpsc::channel(1);
            let (ready, mut signals) = mpsc::channel(1);
            let worker = std::thread::spawn(move || {
                let mut calls = 0;
                gpu_worker(
                    std::sync::Arc::new(std::sync::Mutex::new(input)),
                    ready,
                    |inputs: Vec<Vec<f32>>| {
                        calls += 1;
                        if calls == 1 {
                            Err("model execution failed".to_string())
                        } else {
                            Ok(inputs
                                .into_iter()
                                .map(|tensor| {
                                    tensor.into_iter().map(|value| value + 100.0).collect()
                                })
                                .collect())
                        }
                    },
                );
                assert_eq!(calls, 2);
            });

            for should_fail in [true, false] {
                assert_eq!(timeout(LIMIT, signals.recv()).await.unwrap(), Some(()));
                let mut jobs = Vec::new();
                let mut replies = Vec::new();
                for value in 0..3 {
                    let (reply, receiver) = oneshot::channel();
                    jobs.push(Job {
                        tensor: vec![value as f32],
                        reply,
                        deadline: Instant::now() + Duration::from_secs(30),
                        admission_timestamp: std::time::Instant::now(),
                    });
                    replies.push(receiver);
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
                        assert_eq!(result, Ok(vec![value as f32 + 100.0]));
                    }
                }
            }
            drop(batches);
            while timeout(LIMIT, signals.recv()).await.unwrap().is_some() {}
            worker.join().expect("worker panicked");
        }
    }
}
