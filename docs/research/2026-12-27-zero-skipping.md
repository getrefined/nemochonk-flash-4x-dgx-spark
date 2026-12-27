# `s11`: GPTQ decode copies, zero-skipping experts, and prompts read in one pass

2026-12-27. Three patches on top of `s10` (0119 to 0121), measured on four Sparks through a 200G
switch with the GPU clock uncapped, as for [`s10`](2026-12-27-integer-decode-copies.md). Not
measured on a ring.

## What changed

- **`0119`, given integer codes.** The decode copies of the dense layers come from GPTQ instead of
  plain rounding: 5 bits, and 4 bits for the input projection of linear attention. GPTQ used
  8,192 recorded input rows a layer, groups of 64 and damping 0.1. Layers split by input over the Sparks
  were corrected as whole matrices. Plain 5-bit rounding used about half of the 1% allowance.
- **`0120`, zero-skipping.** The experts' activation is a clamped squared ReLU, so many of the values
  that go into the second matrix are exactly zero: 77% on average in a sample of five layers. The
  matrix is stored by column, and steps of up to 48 rows read only the columns that are needed.
- **`0121`, state saved inside the pass.** To cache a prompt, vLLM stopped at the last
  512-token boundary, saved the linear-attention state and read the rest in a second pass. The b12x
  prefill can write that state on the way, so one pass is enough.

## One copy of the matrix, not two

The b12x prompt kernel needs its own tile layout. Two copies do not fit in memory. The column
layout therefore replaces the tiles in place (same bytes, plus about 44 MB a layer for scales), and
a prompt pass rebuilds the tiles of one layer at a time in a scratch buffer: about 6 ms a layer, 0.22 s a pass.
That is why prefill is 4 to 6% slower at 46K and 120K tokens.

## Kernel time

One GPU, 36 layers, 77% zeros, against the b12x kernel that `s10` uses for these steps:

| Rows in the step | b12x | Zero-skipping |
|---:|---:|---:|
| 1 | 2.48 ms | 0.87 ms |
| 3 | 7.01 ms | 2.17 ms |
| 12 | 27.4 ms | 7.84 ms |
| 48 | 106.8 ms | 30.4 ms |

At 16 users `s11` is about 10% slower than `s10`. Steps of 9 to 48 rows now take the small-step path,
where the first expert matrix is read again for every row. The likely fix is to group rows by
expert; that is not done yet.

## Speed (tokens a second in total)

Ranges cover repeated runs and temperatures 0 and 1.

| Configuration | ms a step, 1 user | 1 user | 4 users | 16 users | Prefill 46K | Follow-up turn |
|---|---:|---:|---:|---:|---:|---:|
| `s10` | 32.2 | 65 to 67 | 130 to 139 | 249 to 255 | about 3,300 | |
| + GPTQ copies | 29.6 | 71 to 73 | 142 to 147 | 251 to 260 | 3,291 | 0.83 s |
| + zero-skipping | 25.9 | 82 to 83 | 151 to 157 | 223 to 231 | 3,137 | 1.28 s |
| + state saved in the pass | 26.0 | 80 to 82 | 145 to 165 | 225 to 233 | about 3,150 | 0.94 s |
| **`s11` with the GPTQ codes** | **26.0 to 27.0** | **79 to 84** | **146 to 160** | **225 to 228** | **3,128 to 3,148** | **0.95 s** |
| `s11` without them (6-bit rounding) | 28.7 | 72 | 143 to 153 | 220 to 222 | 3,153 | 0.95 s |

A follow-up turn is the time to the first token after about 1,500 new tokens on a cached 19K prompt.

## Accuracy gate (against the BF16 reference)

| Check | `s11` with the GPTQ codes | `s11` without them |
|---|---|---|
| Prefill path | +0.348% [+0.273, +0.421] | not run |
| Decode path, 8 at a time | +0.329% [+0.262, +0.404]; built image +0.319% [+0.247, +0.390] | +0.280% [+0.212, +0.345] |
| Tool calls (reference 128 of 130) | 128 | not run |
| Coding, 120 tasks | 120 | not run |
| Five facts at 30K and 120K tokens | 5 of 5, 5 of 5 | 120K: 5 of 5 |

The prefill path, tool calls, coding and 30K retrieval were run with the same engine code mounted
over the `s10` image. The built image, with nothing mounted over it, then gave the speeds, the decode-path score and
the 120K retrieval. An earlier build without the final checks and FP32 sums passed 119 of 120 coding tasks: one reply hit the token limit.

**Saved states.** Eight prompts were read together while two other requests were decoding, then
continued from the cache. The share of next-token probability that moved against a fresh read, over 21
continuations on the built image: mean 0.014, worst 0.087. Two fresh reads differ by 0.008 and 0.054. A
deliberately wrong text at the join gives 0.348 and 0.969, so the test can see a fault.

## Notes

- The zero-skipping kernel sums in FP32 and rounds once. Repeated runs of the kernel agree to about
  2e-4 or better; the `s10` kernel adds in BF16 and varies by about 1% from run to run.
- About 16 GiB stays free on the first Spark with the 16 GiB KV cache. Start to ready takes 270 to 280 s.
- `ZERO_SKIP_ROWS=0` or `SAVE_STATE_IN_PASS=0` in front of `deploy/serve-fast.sh` switches one off.
- The idea of storing an expert matrix by column to skip zeros comes from Basalt.
