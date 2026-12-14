# Benchmark

How newt and Triton compare when they serve the same model on the same GPU, with and
without dynamic batching: throughput, latency, CPU and memory.

## Setup

The machine is a Scaleway `L4-1-24G` instance, with an NVIDIA L4 (24 GB) and 8 vCPU of an
AMD EPYC 7413. Each server runs alone, pinned to 4 of those vCPU:

- newt `ort-cuda`, on onnxruntime 1.32;
- Triton `26.11-py3` with its onnxruntime backend, on onnxruntime 1.31.1;
- the same Triton started with `--pinned-memory-pool-byte-size=16777216`, which shrinks
  its pinned memory pool from 256 MB to 16 MB;
- Triton `25.10-py3`, on onnxruntime 1.23.1.

The model is ResNet50 v1 (ONNX, FP32, input `1x3x224x224`) with one GPU instance.
Every server keeps onnxruntime's default, which allows TF32 on this GPU.

`perf_analyzer` 2.61 sends the requests from the same machine over loopback, pinned to the
other 4 vCPU, so the network plays no part. It goes from concurrency 1 to 64, over gRPC
and HTTP, and measures each step until three 5 s windows agree within 10%.

Every server gets the same `config.pbtxt`, in two versions:

- no batching, `max_batch_size: 1`: every request runs on its own;
- dynamic batching, `max_batch_size: 32` and `max_queue_delay_microseconds: 2000`.

The whole sequence runs twice, the second time in reverse order. At the end, every server
gets the same input and returns class 905; the outputs differ from newt's by at most 0.004.

The scripts are in
[newt-bench](https://github.com/jordandelbar/newt-bench/tree/9db5755b7c60504711a0c18c86f42030a208838e).
The newt image was built from the code of commit
[`6747b5a0`](https://github.com/jordandelbar/newt/commit/6747b5a09ac55f43148b15739a8df4a42d6f1341),
recorded in the data as `83abab41` before it was merged.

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

Newt idles at about 530 MiB of memory and 0.1% of a core, Triton 26.11 at about 1120 MiB
and 0.8%. Under load, newt peaks at 950 to 1300 MiB and Triton at 1700 to 1830 MiB. The
smaller pinned memory pool saves Triton about 250 MiB. The newt image is 3.2 GB against
26.8 GB for Triton's `py3` image, which ships several backends.

Without batching, the GPU is the limit. Every server reaches it at about 480 to 490
inferences/s, with the same latency.

With dynamic batching, newt climbs to about 950 to 1000 inferences/s at concurrency 16.
The Tritons keep up until concurrency 2 to 4, then fall below 250 inferences/s and stay
there until concurrency 64, in both rounds. The drop does not always start at the same
point: in round 1, Triton 26.11 still served 798 inferences/s at concurrency 8 over gRPC.
Triton 25.10 also peaks at 4.4 GB of GPU memory under batching, against 1.3 GB for 26.11.

CPU per inference is the CPU time a server used divided by the inferences it served.

### Limits

The benchmark uses one model, one GPU and fixed concurrency steps, with the client on the
same machine. Other models, other GPUs or a real network can change the numbers. Triton's
other backends, TensorRT among them, are not measured yet.

## Raw numbers

Run `20261215T164842Z`.

### No batching, gRPC

Inferences/s, round 1 / round 2.

| Concurrency | newt      | Triton 26.11 | Triton 26.11 pinned | Triton 25.10 |
| ----------- | --------- | ------------ | ------------------- | ------------ |
| 1           | 406 / 408 | 425 / 424    | 422 / 423           | 429 / 425    |
| 2           | 485 / 485 | 480 / 479    | 482 / 482           | 485 / 482    |
| 4           | 486 / 484 | 483 / 481    | 482 / 482           | 488 / 484    |
| 8           | 484 / 484 | 484 / 484    | 480 / 476           | 486 / 481    |
| 16          | 484 / 482 | 484 / 482    | 483 / 480           | 487 / 479    |
| 32          | 482 / 482 | 484 / 480    | 481 / 481           | 489 / 483    |
| 64          | 483 / 482 | 483 / 479    | 481 / 480           | 488 / 481    |

### No batching, HTTP

Inferences/s, round 1 / round 2.

| Concurrency | newt      | Triton 26.11 | Triton 26.11 pinned | Triton 25.10 |
| ----------- | --------- | ------------ | ------------------- | ------------ |
| 1           | 447 / 441 | 391 / 393    | 392 / 391           | 392 / 393    |
| 2           | 486 / 480 | 498 / 494    | 493 / 490           | 495 / 488    |
| 4           | 484 / 479 | 494 / 497    | 492 / 490           | 493 / 489    |
| 8           | 486 / 479 | 495 / 486    | 495 / 489           | 491 / 495    |
| 16          | 483 / 478 | 484 / 484    | 492 / 483           | 479 / 484    |
| 32          | 482 / 478 | 493 / 486    | 490 / 490           | 486 / 488    |
| 64          | 481 / 480 | 494 / 481    | 488 / 490           | 494 / 490    |

### Dynamic batching, gRPC

Inferences/s, round 1 / round 2.

| Concurrency | newt      | Triton 26.11 | Triton 26.11 pinned | Triton 25.10 |
| ----------- | --------- | ------------ | ------------------- | ------------ |
| 1           | 223 / 224 | 225 / 225    | 225 / 225           | 225 / 227    |
| 2           | 377 / 377 | 388 / 385    | 388 / 389           | 384 / 386    |
| 4           | 600 / 601 | 596 / 597    | 597 / 596           | 635 / 631    |
| 8           | 860 / 819 | 798 / 64     | 68 / 68             | 82 / 81      |
| 16          | 953 / 983 | 122 / 126    | 124 / 127           | 160 / 156    |
| 32          | 821 / 868 | 197 / 190    | 231 / 192           | 243 / 236    |
| 64          | 736 / 735 | 402 / 390    | 533 / 521           | 494 / 486    |

### Dynamic batching, HTTP

Inferences/s, round 1 / round 2.

| Concurrency | newt       | Triton 26.11 | Triton 26.11 pinned | Triton 25.10 |
| ----------- | ---------- | ------------ | ------------------- | ------------ |
| 1           | 234 / 233  | 212 / 212    | 215 / 215           | 214 / 216    |
| 2           | 405 / 403  | 352 / 375    | 375 / 348           | 373 / 372    |
| 4           | 631 / 632  | 575 / 34     | 551 / 36            | 615 / 599    |
| 8           | 839 / 841  | 70 / 68      | 69 / 70             | 81 / 82      |
| 16          | 948 / 1013 | 104 / 100    | 106 / 134           | 120 / 122    |
| 32          | 883 / 861  | 190 / 178    | 188 / 186           | 226 / 222    |
| 64          | 740 / 742  | 405 / 386    | 382 / 394           | 479 / 494    |

### Footprint

Ranges over both rounds and both configurations.

|                                     | newt        | Triton 26.11 | Triton 26.11 pinned | Triton 25.10 |
| ----------------------------------- | ----------- | ------------ | ------------------- | ------------ |
| Memory at idle, MiB                 | 512 to 541  | 1110 to 1132 | 852 to 892          | 903 to 923   |
| Peak memory, MiB                    | 950 to 1304 | 1708 to 1832 | 1465 to 1625        | 2101 to 2277 |
| CPU at idle, % of a core            | 0.1         | 0.7 to 0.8   | 0.7 to 0.9          | 0.2          |
| Startup until the model is ready, s | 0.9 to 1.5  | 1.9          | 1.7                 | 1.4 to 1.8   |
| GPU memory at idle, MiB             | 318         | 402          | 402                 | 398 to 400   |
| Peak GPU memory, MiB                | 380 to 1488 | 540 to 1310  | 540 to 1310         | 430 to 4400  |
| Image size, uncompressed, GB        | 3.2         | 26.8         | 26.8                | 19.9         |
