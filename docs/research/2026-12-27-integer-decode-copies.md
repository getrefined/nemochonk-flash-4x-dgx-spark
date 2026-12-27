# `s10`: 6-bit copies of the dense layers for decoding, and a two-stage `lm_head`

2026-12-27. Two patches on top of `s8`, for the time a step takes when few tokens are
decoded at once. Weights, prefill path, sampling and drafting are as in `s8`.

**These runs used four Sparks on a 200G switch with b12x's all-reduce in its direct mode**
(`VLLM_ALLREDUCE_B12X_ROCE_RING=0`), not the switchless ring of the earlier pages. Compare
the rows on this page with each other, not with the `s8` page. The ring has not been
measured with `s10`. The GPU clock was not capped (2,400 to 2,500 MHz under load); the `s8` page
was measured with a 2,200 MHz cap.

## Where a one-user step went (`s8`, `nsys`, all ranks alike)

| Part | ms of 38.8 |
|---|---:|
| MXFP8 dense layers | 16.8 |
| Routed experts | 12.5 |
| All-reduce | 4.1 |
| `lm_head` | 2.15 |
| BF16 dot products | 1.2 |

The dense layers and the experts both read their weights at 250 to 260 GB/s, which is what the
memory gives. A faster kernel would not help; fewer bytes do.

## What changed

- **`0118`, integer decode copies.** Every MXFP8 dense layer also keeps an integer copy, which
  steps of up to 48 rows use. Longer steps (prefill) keep the MXFP8 weights.
- **`0117`, two-stage `lm_head`.** For up to 8 rows an INT4 copy scores the vocabulary and the
  best 128 entries of each row on each rank are scored again with the exact BF16 weights. On
  7,163 rows of real text the top word never differed from the exact head's on any rank.

## Why 6 bits can be as accurate as MXFP8

Relative error of a layer's output on random inputs, for real layers of this model:

| Format | Bits a weight, with scales | Error |
|---|---:|---:|
| MXFP8 | 8.25 | 2.6 to 2.8% |
| 6-bit, groups of 128 | 6.19 | 2.4 to 2.5% |
| 5-bit, groups of 64 | 5.38 | 4.3 to 4.5% |
| 4-bit, groups of 64 | 4.31 | 8.9 to 9.3% |

MXFP8 spends bits on a range that these weights do not use. The integer copies fit a scale and
a zero point to each group.

**The copy must come from the BF16 original.** Made from the MXFP8 values it is rounded twice,
and the decode-path perplexity change was +0.446% instead of +0.253%.

## Speed (tokens a second in total)

| Configuration | ms a step, 1 user | 1 user | 4 users | 16 users |
|---|---:|---:|---:|---:|
| `s8` | 37.3 to 38.0 | 54.2 to 58.0 | 116 to 133 | 236 to 247 |
| + two-stage head | 36.3 | 56.9 to 59.3 | 122 to 135 | 237 to 241 |
| + 6-bit copies, up to 8 rows | 32.2 | 64.6 to 65.8 | 126 to 130 | 237 to 238 |
| **+ 6-bit copies, up to 48 rows (`s10`)** | **32.2** | **63.7 to 66.3** | **133 to 144** | **243 to 255** |
| 5-bit copies (groups of 64), up to 48 rows | 30.6 | 66.8 to 68.1 | 137 to 139 | 245 to 252 |

Ranges cover temperature 0 and 1. Prefill of 46K tokens is unchanged at about 3,300 tokens a
second, and of 120K at about 2,830 (`s8` 2,826, `s10` 2,827, one run each); the first long prompt
after a start can be slower.

## Accuracy gate (against the BF16 reference)

| Check | `s8` | 6-bit | 5-bit |
|---|---|---|---|
| Decode path, one request at a time | +0.260% [+0.191, +0.336] | +0.253% [+0.184, +0.320] | +0.569% [+0.482, +0.654] |
| Decode path, 8 at a time | | +0.267% [+0.192, +0.339] | |
| Prefill path | +0.488% [+0.423, +0.554] | +0.478% [+0.417, +0.538] | |
| Tool calls (reference 128 of 130) | 128 | 128 | 128 |
| Coding, 120 tasks a round | 119 | 120, 120 | 119, 120, 120 |
| Five facts at 40K and 200K tokens | | 5 of 5, 5 of 5 | 5 of 5, 5 of 5 |

The one-at-a-time, prefill and retrieval rows were run with the copies used for up to 8 rows;
the 8-at-a-time row, the tool calls and one coding round were repeated with 48.

The built image, with nothing mounted over it, was started from `deploy/serve-fast.sh` and gave the
speeds above and +0.307% [+0.238, +0.379] on the decode path with 8 requests at a time.

6 bits is the default: 5 bits is about 5% faster for one user only and uses about half of the
1% allowance. To try it: `DECODE_BITS=5 DECODE_GROUP=64 deploy/serve-fast.sh`.

## Cost

About 2.4 GiB more memory on each Spark, plus the INT4 copy of the head. Start to ready
takes 260 to 285 s.
