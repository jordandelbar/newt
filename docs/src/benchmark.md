# Benchmark

How newt and Triton compare when they serve the same model on the same GPU, with and
without dynamic batching: throughput, latency, CPU and memory.

In short: newt and Triton serve this model at the same speed. Newt uses about half the
memory, starts in half the time, and its image is a tenth of the size. Triton 26.11 as
NVIDIA ships it slows down under dynamic batching. The cause is the onnxruntime release it
bundles: with onnxruntime 1.32, Triton keeps up with newt.

## Setup

The machine is a Scaleway `L4-1-24G` instance, with an NVIDIA L4 (24 GB) and 8 vCPU of an
AMD EPYC 7413. Each server runs alone, pinned to 4 of those vCPU:

- newt `ort-cuda`, on onnxruntime 1.32.0 and cuDNN 9.20;
- Triton `26.11-py3` with its onnxruntime backend, on onnxruntime 1.31.1 and cuDNN 9.28;
- the same Triton with its onnxruntime backend
  [built from source](https://github.com/jordandelbar/newt-bench/tree/3efdb39be880720f8321b715dffb634d0ffbb336/triton-ort) against onnxruntime 1.32.0, the release newt
  links. The image and its cuDNN stay the same.

The model is ResNet50 v1 (ONNX, FP32, input `1x3x224x224`) with one GPU instance.
Every server keeps onnxruntime's default, which allows TF32 on this GPU.

`perf_analyzer` 2.61 sends the requests from the same machine over loopback, pinned to the
other 4 vCPU, so the network plays no part. It goes from concurrency 1 to 64, over gRPC
and HTTP, and measures each step until three 5 s windows agree within 10%.

Every server gets the same `config.pbtxt`, in two versions:

- no batching, `max_batch_size: 1`: every request runs on its own;
- dynamic batching, `max_batch_size: 8` and `max_queue_delay_microseconds: 2000`.

The whole sequence runs twice, the second time in reverse order. At the end, every server
gets the same input and returns class 905; the outputs differ from newt's by at most 0.003.

The scripts are in [newt-bench](https://github.com/jordandelbar/newt-bench/tree/3efdb39be880720f8321b715dffb634d0ffbb336). The newt image was built from commit
[`49b0a3df`](https://github.com/jordandelbar/newt/commit/49b0a3dfbeef56c83762e1e6d392fc1ba6209aae).

## Results

Hover a chart to read its values. The tables below give the throughput, and
[benchmark-data.js](benchmark-data.js) has every measured value.

<iframe id="bench" src="benchmark-charts.html" title="Newt and Triton benchmark charts"
        style="width:100%;height:1400px;border:0"></iframe>

<script>
{
  const frame = document.getElementById("bench");
  const isDark = () => ["navy", "coal", "ayu"].some(c => document.documentElement.classList.contains(c));
  const sync = () => {
    const doc = frame.contentDocument;
    if (doc) doc.documentElement.dataset.theme = isDark() ? "dark" : "light";
  };
  frame.addEventListener("load", () => {
    sync();
    const body = frame.contentDocument.body;
    new ResizeObserver(() => { frame.style.height = body.scrollHeight + "px"; }).observe(body);
  });
  new MutationObserver(sync).observe(document.documentElement, { attributeFilter: ["class"] });
}
</script>

Without batching, the GPU is the limit. Every server reaches it at 480 to 515
inferences/s, with the same latency.

With dynamic batching, newt and Triton on onnxruntime 1.32 climb together to about 1000
inferences/s from concurrency 16, with similar p99 latency. Newt is about 3% ahead over
gRPC, and they are even over HTTP.

Triton 26.11 as shipped keeps up until concurrency 4, then drops to about 68 inferences/s
at concurrency 8, with a p99 latency above 120 ms. At concurrency 32 and 64 it is back
near 1000. Concurrency 16 is unstable: one HTTP measurement never settled.

Newt idles at about 500 to 540 MiB of memory and 0.1% of a core, Triton at about 1100 MiB
and 0.7%. Under load, newt peaks at 940 to 1260 MiB and Triton at 1690 to 2030 MiB. On
the GPU, newt peaks at 514 MiB and Triton at about 800 MiB. Newt is ready 0.9 s after it
starts, Triton after 1.9 s. The newt image is 3.2 GB against 26.8 GB for Triton's `py3`
image, which ships several backends.

CPU per inference is the CPU time a server used divided by the inferences it served.

### Why Triton 26.11 slows down under batching

With dynamic batching, consecutive batches often have different sizes. onnxruntime 1.31
keeps one cuDNN plan per convolution, for the last input shape it saw, so every change of
batch size rebuilds the plans of all 53 convolutions of ResNet50
([onnxruntime#33769](https://github.com/microsoft/onnxruntime/issues/33769)). A slower
batch leaves the queue uneven, so the next batch has another size and pays again. When
the queue is always full, at concurrency 32 and 64, every batch has 8 requests and the
cost disappears.

onnxruntime 1.32 keeps the last 8 plans per convolution
([onnxruntime#33123](https://github.com/microsoft/onnxruntime/pull/33123)). On an RTX 2060,
a loop over ResNet50 that alternates between two batch sizes takes 44 ms per run on 1.31
and 5 ms on 1.32.

### Why batches stop at 8

Above 8 batch sizes, onnxruntime 1.32's cache keeps evicting plans, and both servers rebuild
them ([onnxruntime#34590](https://github.com/microsoft/onnxruntime/issues/34590)). How much
that costs depends on cuDNN: cycling through 9 to 16 batch sizes takes 16 to 19 ms per run
with cuDNN 9.20 (newt) and 49 ms with cuDNN 9.28 (Triton 26.11), against 9.5 ms when all
sizes fit the cache. In a [previous run](https://github.com/jordandelbar/newt-bench/tree/d1d86d3c8abcb916561fe1cd31d04840b4205188) with `max_batch_size: 32`, from
concurrency 32 newt fell from about 1000 to 740 inferences/s and Triton on onnxruntime
1.32 to 375 to 600. With at most 8 batch sizes, both stay inside the cache, and the
result no longer depends on the cuDNN version each image ships.

The same run also measured Triton with `--pinned-memory-pool-byte-size=16777216`: a 16 MB
pinned memory pool instead of 256 MB saves Triton about 240 MiB of memory and does not
change its throughput.

### Limits

The benchmark uses one model, one GPU and fixed concurrency steps, with the client on the
same machine. Other models, other GPUs or a real network can change the numbers. Triton's
other backends, TensorRT among them, are not measured yet.

## Raw numbers

Run `20261221T200535Z`. Inferences/s, round 1 / round 2.

### No batching, gRPC

| Concurrency | newt      | Triton 26.11 | Triton, onnxruntime 1.32 |
| ----------- | --------- | ------------ | ------------------------ |
| 1           | 410 / 413 | 429 / 424    | 438 / 434                |
| 2           | 489 / 490 | 487 / 488    | 505 / 497                |
| 4           | 491 / 490 | 478 / 483    | 503 / 498                |
| 8           | 492 / 493 | 484 / 487    | 502 / 499                |
| 16          | 491 / 490 | 492 / 484    | 502 / 498                |
| 32          | 490 / 490 | 486 / 486    | 500 / 500                |
| 64          | 491 / 491 | 482 / 490    | 500 / 498                |

### No batching, HTTP

| Concurrency | newt      | Triton 26.11 | Triton, onnxruntime 1.32 |
| ----------- | --------- | ------------ | ------------------------ |
| 1           | 448 / 442 | 390 / 384    | 399 / 398                |
| 2           | 490 / 486 | 497 / 498    | 516 / 514                |
| 4           | 488 / 486 | 461 / 500    | 514 / 512                |
| 8           | 488 / 485 | 488 / 498    | 512 / 506                |
| 16          | 487 / 485 | 501 / 499    | 503 / 511                |
| 32          | 487 / 486 | 500 / 480    | 503 / 506                |
| 64          | 486 / 486 | 501 / 493    | 513 / 509                |

### Dynamic batching, gRPC

| Concurrency | newt        | Triton 26.11 | Triton, onnxruntime 1.32 |
| ----------- | ----------- | ------------ | ------------------------ |
| 1           | 224 / 224   | 225 / 225    | 228 / 229                |
| 2           | 378 / 378   | 391 / 388    | 390 / 388                |
| 4           | 602 / 602   | 596 / 597    | 607 / 603                |
| 8           | 903 / 846   | 66 / 67      | 842 / 892                |
| 16          | 1014 / 1009 | 960 / 932    | 976 / 981                |
| 32          | 1006 / 1004 | 952 / 954    | 967 / 970                |
| 64          | 1002 / 1002 | 955 / 950    | 967 / 969                |

### Dynamic batching, HTTP

| Concurrency | newt        | Triton 26.11 | Triton, onnxruntime 1.32 |
| ----------- | ----------- | ------------ | ------------------------ |
| 1           | 232 / 234   | 215 / 211    | 216 / 218                |
| 2           | 405 / 403   | 374 / 379    | 376 / 375                |
| 4           | 630 / 632   | 580 / 579    | 587 / 561                |
| 8           | 944 / 944   | 68 / 69      | 803 / 832                |
| 16          | 1018 / 1018 | - / 142      | 1003 / 1016              |
| 32          | 1009 / 1010 | 1004 / 1004  | 1012 / 1014              |
| 64          | 1010 / 1009 | 992 / 994    | 1012 / 1012              |

### Footprint

Ranges over both rounds and both configurations.

|                                     | newt        | Triton 26.11 | Triton, onnxruntime 1.32 |
| ----------------------------------- | ----------- | ------------ | ------------------------ |
| Memory at idle, MiB                 | 496 to 541  | 1110 to 1132 | 1096 to 1097             |
| Peak memory, MiB                    | 938 to 1258 | 1703 to 1802 | 1687 to 2031             |
| CPU at idle, % of a core            | 0.1 to 0.2  | 0.7 to 0.8   | 0.7 to 0.8               |
| Startup until the model is ready, s | 0.9 to 1.0  | 1.9          | 1.9                      |
| GPU memory at idle, MiB             | 318         | 402          | 398                      |
| Peak GPU memory, MiB                | 380 to 514  | 540 to 798   | 408 to 794               |
| Image size, uncompressed, GB        | 3.2         | 26.8         | 26.8                     |
