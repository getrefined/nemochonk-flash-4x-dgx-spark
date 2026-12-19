# Step one: where a step's time goes, draft count, prefill chunk size

2026-12-19, four DGX Sparks in a ring, image `spark-m5f:ring-fast` (quantised draft head,
small router kernel, RDMA all-reduce in ring mode, repeatable mode), 1M context limit. No code
change; three questions the research round left open. Speed is `speed.py`, short prompts.

## Fixed cost and cost per position

No draft tokens, so one position per user and step time = 1 / per-user decode speed.

| Users | Total tok/s | Per user | Step, ms |
|---|---|---|---|
| 1 | 18.9 | 19.0 | 52.6 |
| 2 | 35.5 | 18.0 | 55.6 |
| 3 | 49.1 | 16.6 | 60.2 |
| 4 | 61.4 | 15.6 | 64.1 |
| 6 | 80.9 | 13.7 | 73.0 |
| 8 | 99.0 | 12.6 | 79.4 |
| 12 | 130.9 | 11.1 | 90.1 |
| 16 | 158.3 | 10.1 | 99.0 |

- From one to eight users the step grows by about **3.8 ms per position**; a straight line
  through those points starts at about **49 ms**. From eight to sixteen the slope falls to
  about 2.5 ms, as positions begin to share experts.
- **So about 93% of a one-user step is fixed cost**, the same whether one position is computed
  or several. Reading one position's experts is a small part.
- The research note's fit from two points (52 ms + 4.9 ms per position) had the right shape;
  these are the measured values on the current stack.
- What the 49 ms consists of (trunk reads, kernel launches, attention, sampling) is still not
  known. That needs a profile, and it is where one-user speed is decided.

## Draft tokens: two or three

One user three times, then four and sixteen users. Acceptance from the engine's counters.

| Draft tokens | 1 user, three runs | 4 users | 16 users | Tokens per step | Step, 1 user |
|---|---|---|---|---|---|
| 0 | 18.9 | 61.4 | 158.3 | 1.00 | 52.6 ms |
| 1 | 29.1, 29.1, 29.1 | 84.5 | 198.1 | 1.72 | 58.7 ms |
| 2 | 32.1, 32.0, 32.0 | 89.6 | 207.7 | 2.12 | 65.4 ms |
| 3 | 31.0, 31.0, 31.0 | 89.4 | 200.6 | 2.37 | 75.7 ms |

- **Two draft tokens are best or equal at every load**, and the result repeats to 0.1 tok/s:
  +3% over three for one user, +3.5% at sixteen.
- Each draft token adds 6.1, 6.7 and then **10.3 ms**. The first two are close to one
  position (3.8 ms) plus one pass of the draft model. The third costs about 4 ms more than
  that, so the earlier observation stands on this stack too: the third draft token is the
  dear one. The research round's reading, that the third is normal and the second cheap, is
  not what these numbers show. Why is still unknown.

## Prefill chunk size

`--max-num-batched-tokens`, one 120K-token prompt (`tools/needle.py`), two draft tokens.

| Chunk | Prefill, tok/s | First token | Retrieval | 1 user decode |
|---|---|---|---|---|
| 2,048 | 1,853 | 64.8 s | 5 of 5 | 32.0 |
| 4,096 | 2,043 | 58.8 s | 5 of 5 | 32.0 |
| 8,192 (default) | 2,123 | 56.6 s | 5 of 5 | 32.0 |
| 16,384 | 2,194 | 54.7 s | 5 of 5 | 32.1 |

- **Chunk size is not a lever.** Larger is slightly better (+3% from 8,192 to 16,384) and
  there is no cliff at any size tried. Memory at 16,384 with a 1M-token prompt was not tested,
  so the default stays.

## What this changes

- For one user the target is the 49 ms fixed part: trunk precision and trunk kernels, the
  linear-attention decode kernel, and whatever a profile finds. Fewer expert bytes will not
  help one user much.
- For many users both parts matter: at sixteen users the fixed part is still half the step.
- Keep two draft tokens.
- Prefill needs kernel work, not settings.

## The two new patches (image `ring-s1`)

`ring-s1` is `ring-fast` plus patches 0104 and 0105. Same settings as above, two draft tokens.

### 0104, fused linear-attention decode kernel

| | 1 user | 4 users | 16 users | Acceptance | Prefill at 120K | Retrieval |
|---|---|---|---|---|---|---|
| `ring-fast` | 32.0 | 89.6 | 207.7 | 2.12 | 2,123 | 5 of 5 |
| `ring-s1`, `VLLM_ML5_GDP_FUSED_DECODE=1` | 33.3 | 93.4 | 209.0 | 2.21 | 2,124 | 5 of 5 |
| Change | +4.1% | +4.2% | +0.6% | | none | |

- A one-user step falls from 65.4 to about 63.7 ms, so the kernel saves about 1.7 ms a step.
- Prefill does not change, as expected: the kernel only runs on decode and verify windows.
- **Accuracy is not yet measured.** The scoring capture is byte-identical to `ring-fast`, but
  that proves nothing here. The capture scores a prompt in one prefill pass, and this kernel
  never runs in prefill. The patch computes the gates inside the kernel, so decode output can
  differ in the last bits. A decode-path check is being added to `tools/gate` for this.
- The tile size was left at its default. A sweep (`VLLM_ML5_GDP_FUSED_DECODE_BV`) is still to
  do; sixteen users is where it could matter.

### 0105, batch-sharded sampling

**Does not start on the ring.** Warm-up fails in `all_to_all_vocab_shards` with an NCCL error:
a queue pair between two Sparks that are not neighbours times out.

- Sharded sampling sends each rank's slice of the logits straight to the rank that will
  sample that request, so every rank must reach every other rank.
- In a four-node ring each Spark is cabled to two neighbours. The Spark opposite has no
  RDMA path. NCCL's ring all-reduce and all-gather only ever talk to neighbours, which is why
  nothing else has hit this.
- Ways forward, in order of preference:
  1. **The switch.** Every pair is reachable and the patch should work unchanged. Retest then.
  2. A ring version of the exchange: two rounds between neighbours, the second relaying the
     opposite rank's slice. A day of work for a gain upstream only reports at large batches.
  3. Routing between opposite Sparks through a neighbour. RoCE v2 can be routed, but the
     middle Spark would forward in software. Not tried.
- The patch stays in the image. It does nothing unless `--enable-batch-sharded-sampling` is
  passed.
