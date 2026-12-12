use std::time::Duration;

use tokio::sync::mpsc;

use super::{Batch, Job};

const POLL: Duration = Duration::from_micros(50);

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
