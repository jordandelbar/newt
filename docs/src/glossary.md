# Glossary

## Backend

The library newt uses to run a model: ONNX Runtime (on GPU or CPU), tract or TensorRT.

## Batch

A group of [requests](#request) that newt runs through the model in a single call.
Their [rows](#row) are stacked, so three requests of 1, 2 and 1 rows become one input of
4 rows. A batch holds at most `max_batch_size` rows.

## Delay

How long newt may keep a [batch](#batch) open so more requests can join it, set by
`max_queue_delay_microseconds`. It counts from the moment the batch's first request
arrived.

## Instance

A copy of the model loaded in memory. `instance_group [ { count: 2 } ]` loads two, each
with its own [worker](#worker), so two batches can run at the same time.

## Model repository

The folder newt loads models from. Each model is a subfolder holding a `config.pbtxt`
and numbered version folders. Newt serves the highest version.

## Queue

Where [requests](#request) wait between the moment newt accepts them and the moment
their batch goes to a [worker](#worker). This includes requests sitting in a batch
that is still filling. `max_queue_size` caps how many it holds.

## Request

One inference call from a client, over HTTP or gRPC. It carries one or more
[rows](#row).

## Row

One item in a [request](#request), such as one image or one sentence. Rows are the first
dimension of each input: an input of shape `[2, 3, 224, 224]` holds 2 rows of
`[3, 224, 224]`. `max_batch_size` counts rows, not requests.

## Shape

The size of an input apart from its first dimension: `[3, 224, 224]` in the example
above. Requests share a [batch](#batch) only when every input has the same shape. For a
text model, the sequence length is part of the shape.

## Timeout

How long a client waits for its answer before getting a 504, set by
`default_timeout_microseconds`.

## Worker

The thread that runs batches on one [instance](#instance). It asks for a new batch
whenever it has room for one. ONNX Runtime and tract workers run one batch at a time.
TensorRT workers run two, so they ask for the next batch while one is still running.
