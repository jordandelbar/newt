# Configuration

Each model folder holds a `config.pbtxt` in Triton's format. Newt reads the fields
below. It logs a warning listing any other field it finds, and refuses to load a model
that uses a feature it does not have.

## Supported fields

| Field                                                                                     | What it does                                                                                                          |
| ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `name`                                                                                    | The model's name. Optional, but it must match the folder name when set.                                               |
| `platform`                                                                                | `onnxruntime_onnx` or `tensorrt_plan`.                                                                                |
| `backend`                                                                                 | `onnxruntime` or `tensorrt`, Triton's other way to pick the platform. Set one or the other, or both if they agree.    |
| `max_batch_size`                                                                          | Most [rows](glossary.md#row) in one [batch](glossary.md#batch). See [below](#max_batch_size) when it is 0 or missing. |
| <code>dynamic_batching.<wbr>max_queue_delay_microseconds</code>                           | How long a batch may wait for more requests: the [delay](glossary.md#delay).                                          |
| <code>dynamic_batching.<wbr>default_queue_policy.<wbr>max_queue_size</code>               | Most requests waiting at once. 0 or missing means no limit.                                                           |
| <code>dynamic_batching.<wbr>default_queue_policy.<wbr>default_timeout_microseconds</code> | How long a client waits before a 504: the [timeout](glossary.md#timeout). 0 or missing means no timeout.              |
| <code>instance_group[0].<wbr>count</code>                                                 | How many [instances](glossary.md#instance) of the model to load.                                                      |
| `cc_model_filenames`                                                                      | TensorRT only: which engine file to load for each GPU compute capability.                                             |
| `default_model_filename`                                                                  | Which model file to load. See [below](#model-files).                                                                  |
| <code>version_policy.<wbr>latest.<wbr>num_versions</code>                                 | Accepted at 1 only.                                                                                                   |

[How batching works](batching.md) explains how the `dynamic_batching` fields shape
batches.

## Model files

Newt looks for the model file in the version folder, in the same order as Triton:

1. For TensorRT, the file `cc_model_filenames` gives for the GPU's compute capability.
2. `default_model_filename`.
3. `model.onnx` for ONNX, `model.plan` for TensorRT.

If that file is missing, the model fails to load. Newt does not try the next one.

A TensorRT engine only runs on the kind of GPU it was built for. To serve one
repository on several kinds of GPU, list one engine per compute capability:

```protobuf
cc_model_filenames [ { key: "7.5" value: "sm_75.fp16.engine" }, { key: "8.9" value: "sm_89.fp16.engine" } ]
```

Newt reads the compute capability of the first GPU only. ONNX models ignore
`cc_model_filenames`, since an ONNX file runs on any GPU.

Newt serves the highest-numbered version folder and ignores the others.

## max_batch_size

When `max_batch_size` is 0 or missing, newt sets it to 4 and logs a warning, as long as:

- the model accepts a batch (its first dimension is dynamic), and
- the config does not list inputs and outputs.

A TensorRT engine built for fewer than 4 rows gets its own maximum instead. In every
other case, 0 means the model takes no batches.

A request with more [rows](glossary.md#row) than `max_batch_size` is refused before it
enters the queue, with Triton's message: `inference request batch-size must be <= 4 for
'resnet'`. HTTP answers 400, gRPC `INVALID_ARGUMENT`.

## Inputs and outputs

Newt reads input and output names, types and shapes from the model file itself, so
`input` and `output` blocks are optional. Whether they are listed still matters:
without a `dynamic_batching` block, an ONNX model that lists them runs each request
alone, and one that does not gets a delay of 0.

## Refused

A model whose config uses any of these does not load:

- `sequence_batching`
- `ensemble_scheduling`
- `version_policy.all` and `version_policy.specific`
- `version_policy.latest.num_versions` above 1

Only the first `instance_group` is used. Newt warns about the others.
