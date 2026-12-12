# How batching in newt works

Newt groups [requests](glossary.md#request) into [batches](glossary.md#batch) so the
model runs once for many of them. Pick a chapter and watch the requests move: each step
explains what just happened.

<iframe id="batching" src="batching-animation.html" title="How newt batches requests"
        style="width:100%;height:1100px;border:0"></iframe>

<script>
{
  const frame = document.getElementById("batching");
  const isDark = () => ["navy", "coal", "ayu"].some(c => document.documentElement.classList.contains(c));
  // Follow the book's theme, and grow the frame to fit the animation so it never scrolls on its own.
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

## When a batch leaves

A batch leaves only when a [worker](glossary.md#worker) has room for one. Newt then
sends the first batch that matches, in this order:

1. <span id="rule-1"></span>The oldest batch, once it has waited its [delay](glossary.md#delay)
   (`max_queue_delay_microseconds`). The delay counts from when its first request
   arrived, including time spent waiting for a busy worker. Under load, batches often
   leave as soon as a worker asks.
2. <span id="rule-2"></span>A full batch: it reached `max_batch_size` [rows](glossary.md#row), or the next request
   would have pushed it past that.
3. <span id="rule-3"></span>The oldest batch, when requests with different [shapes](glossary.md#shape) have
   formed several batches, even if it is neither full nor due. The worker gets work
   right away instead of waiting for a deadline.

If no batch matches yet, newt sleeps 50 µs or until the oldest batch is due, whichever
comes first, then checks again. A batch due in 20 µs gets a 20 µs sleep, not 50, so a
batch never leaves late. The 50 µs checks pick up new requests.

Without `dynamic_batching`, the delay is 0, so a worker that asks gets the oldest batch
at once, with whatever requests joined it while the worker was busy. One exception: an ONNX model whose `config.pbtxt` lists
its inputs and outputs runs each request alone.

## Which requests share a batch

Requests share a batch only when every input has the same shape. A request that would
push a batch past `max_batch_size` starts a new one. A request with more rows than
`max_batch_size` is [refused](configuration.md#max_batch_size) before it reaches the queue.

For text models, the sequence length is part of the shape. Two requests tokenized to 12
and 15 tokens never share a batch. To batch them, pad on the client to a common length:
either one fixed length, or a few standard ones (64, 128, 256) so most requests land on
the same few shapes.

## Queue size and timeouts

`max_queue_size` caps how many requests the [queue](glossary.md#queue) holds, counting
those in batches that are still filling. When it is full, new requests get a 503 at
once. Unset or 0 means no limit.

`default_timeout_microseconds` sets the [timeout](glossary.md#timeout). A client whose
answer is not back in time gets a 504 right away. Its request keeps its place in the
queue until the batch goes to a worker, which then skips it. If the batch is already
running, the request runs to the end anyway. Unset or 0 means no timeout.
