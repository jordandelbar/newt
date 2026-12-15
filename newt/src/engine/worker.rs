use std::time::Duration;

use tokio::sync::{mpsc, oneshot::Sender};

use super::{Batch, Error, InferenceOutput};
use crate::{backend::ModelInstance, metrics::METRICS, tensor::Tensor};

const GPU_SPIN_WINDOW: Duration = Duration::from_micros(100);
const GPU_POLL_INTERVAL: Duration = Duration::from_micros(20);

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

pub(super) fn live_jobs(batch: Batch) -> Batch {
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
