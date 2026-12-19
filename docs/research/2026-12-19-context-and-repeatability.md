# Long context, and why two runs differ

2026-12-19, four DGX Sparks in a ring, image `spark-m5f:ring`, 3-token draft model on,
`MAX_MODEL_LEN=1048576 KV_GIB=10 MAX_SEQS=16`. Everything here is measured on that machine
unless it says otherwise.

## Long context

`tools/needle.py` hides five access phrases at 10%, 30%, 50%, 70% and 90% depth in a prompt of
numbered stock records and asks for all five. One request per length, temperature 0.

| Prompt tokens | Time to first token | Prefill, tok/s | Decode, tok/s | Phrases found |
|---|---|---|---|---|
| 7,973 | 3.7 s | 2,184 | 43.4 | 5 of 5 |
| 29,997 | 12.8 s | 2,346 | 44.8 | 5 of 5 |
| 120,129 | 57.9 s | 2,075 | 45.0 | 5 of 5 |
| 250,417 | 142 s | 1,763 | 40.6 | 5 of 5 |
| 500,792 | 371 s | 1,349 | 38.2 | 5 of 5 |
| 1,001,574 | 1,108 s | 904 | 37.5 | 5 of 5 |

- **Memory.** A 10 GiB KV cache holds 1,239,226 tokens (8 GiB held 928,426), so one full
  context fits with room. Free memory per Spark was 29 to 32 GiB before the 1M request and the
  same after it: the cache is reserved at start. The memory guard never fired.
- **Prefill slows with length**, from about 2,100 tok/s at 120K to 900 tok/s at 1M. A full
  context takes 18.5 minutes to its first token.
- **Decode holds up**: 37.5 tok/s with 1M tokens in context. These answers are five short
  lines copied from the prompt, which the draft model predicts well (mean acceptance 3.3 to
  3.7 of 4), so they are faster than the 25 tok/s of ordinary prose.
- **Raising the limit costs nothing at short context**: one user 25.0 tok/s, four users 74.3
  tok/s, the same as with a 128K limit.
- Chips read 68 to 70 °C after each request, with `deploy/cool.sh` applied.

One retrieval task at one seed is a smoke test of the sparse attention at length, not a
measure of long-context quality.

## Two runs of the same prompt differ

Scoring one prompt six times in a row, one request at a time, gives six different sets of
log-probabilities. They differ from the first scored token, by 0.005 to 0.03 nats per token on
average. Batching is not involved (nothing else is running), and neither is tie-breaking in
the sparse attention (the difference is there at two tokens).

**It is not the ring.** `deploy/probe.sh --repeat 200` all-reduces the same random BF16 input
200 times, for 1, 2, 64 and 1,024 tokens of the model's width, directly and inside a replayed
CUDA graph. Every rank gets one bit-identical result each time.

**vLLM's batch-invariant mode cannot be used to settle it**, for two separate reasons:

1. `VLLM_BATCH_INVARIANT=1` rewrites the NCCL settings to one channel and
   `NCCL_ALGO=ring,tree;allreduce:tree`. A tree over four ranks connects rank 0 to rank 2,
   which a ring has no cable for, so start-up fails after 35 connection retries
   (`ibv_modify_qp ... Connection timed out`, local address on one cable, remote on the
   opposite one). `image/opt/0101` lets that mode keep the ring algorithm, and with it the
   engine gets past NCCL and loads its weights.
2. It then stops with `VLLM batch_invariant mode is not supported for GDN_ATTN`, the model's
   linear attention.

**The lead.** The Humming expert kernel can split a product into slices ("stream-K"). With
more than three slices on SM90 or later, `humming/epilogue/gmem_writer.cuh` adds each slice
into the BF16 output with `atomicAdd`, in whatever order the slices finish. BF16 rounds after
every add, so the order changes the result. Humming's `use_batch_invariant` option turns
stream-K off; `image/opt/0102` exposes it on its own as `VLLM_HUMMING_BATCH_INVARIANT=1`.

**Confirmed.** Image `spark-m5f:ring-det` (`deploy/build-opt.sh "0101 0102" spark-m5f:ring-det`)
started with `EXTRA_ENV="-e VLLM_HUMMING_BATCH_INVARIANT=1"`:

- six runs of each of two prompts give one output, bit for bit;
- two full captures of the baseline prompt set are the same file, byte for byte
  (`data/baseline/2026-12-19-repeatable.json`);
- that capture is as far from each of the two earlier captures as they are from each other
  (top-1 agreement 98.99% and 98.74%, KL 0.0011 and 0.0010, against 98.49% and 0.0011 between
  the two), so it is one more member of the same cloud and not a different answer;
- speed is unchanged: one user 26.9 tok/s decode, four users 73.6 tok/s, sixteen users 181.0
  tok/s in total (183.6 before).

So the run-to-run variation of the stock engine comes from the order of atomic adds in the
Humming expert kernel, and turning stream-K off removes it at no measured cost on this
hardware. This was tested with one request at a time. Whether results also stay the same
when other requests share the batch has not been tested.

What this changes: a lossy speed setting can now be compared with the reference exactly,
instead of against a noise floor of 1.5% of top-1 choices.
