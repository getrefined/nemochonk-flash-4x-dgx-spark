# Sharded latent up-projection, and 4-bit dense linears

2026-12-20. Two questions on the ring, both scored by the accuracy gate (`tools/gate`):
does splitting the latent up-projection across the ranks help, and can any of the dense
linears drop to 4 bits under the 1% rule. Host software: kernel 7.0.0-1027, driver
580.196.07.

## Common settings

- Image `ring-s7`: patches 0102 0004 0005 0008 0009 0010 0013 0011 0103 0104 0105 0201 0202
  0204 0106 0107 0108 0109, on the vendored b12x at `cb71676c`.
- Two draft tokens, quantised draft head, repeatable expert kernel, ring RDMA all-reduce,
  fused linear-attention decode.
- "The 8-bit stack" below is `VLLM_ML5_TRUNK=mxfp8 VLLM_ML5_GDP=mxfp8 VLLM_ML5_LATENT=mxfp8`:
  trunk, linear attention and both latent projections in MXFP8.
- The 1% rule: perplexity may rise by at most 1% against the BF16 reference, on the prefill
  path and on the decode path; no new malformed tool calls. Coding tasks and tool cases act
  as alarms.

## Results

Tokens a second at 1, 4 and 16 users; prefill at a 120K-token prompt. Perplexity change
against the reference with its 95% interval. Every run found 5 of 5 facts.

| Setting | 1 user | 4 users | 16 users | Prefill | Prefill path | Decode path | Verdict |
|---|---|---|---|---|---|---|---|
| 8-bit stack (three runs) | 49.8 | 116 | 240 | 2,325 | +0.49% | +0.29% | pass (gated 19 December) |
| 8-bit stack, up-projection sharded (two runs) | 51.5 | 119 | 242 | 2,319 | +0.46% [0.40, 0.51] | +0.27% [0.20, 0.34] | **pass** |
| Sharded, up-projection left at BF16 (two runs) | 50.8 | 119 | 242 | 2,314 | +0.46% [0.40, 0.52] | +0.31% [0.24, 0.37] | pass, no gain |
| 8-bit stack with latent at 4 bits | 50.9 | 117 | 243 | 2,173 | +0.85% [0.77, 0.94] | +0.48% [0.38, 0.58] | pass, no gain |
| 8-bit stack with linear attention at 4 bits | 53.9 | 120 | 250 | 1,824 | +2.00% [1.89, 2.11] | +0.97% [0.83, 1.13] | **fail** |
| 8-bit trunk, linear attention and latent at 4 bits | 57.1 | 126 | 248 | 1,736 | not gated | not gated | |
| Everything at 4 bits (two runs) | 61.5 | 127 | 250 | 1,539 | +3.28% [3.11, 3.45] | +1.86% [1.68, 2.08] | **fail** |
| Everything at 4 bits, up-projection sharded | 60.5 | 132 | 245 | 1,557 | not gated | not gated | |
| Trunk only at 8 bits (for scale) | 39.4 | 101 | 220 | 2,192 | | | |
| Trunk only at 4 bits | 40.4 | 107 | 225 | 1,864 | | | |

Task checks in every gated run: 127 or 128 of 130 tool cases, none malformed, and 120
coding answers generated. The three new passing settings were run in the sandbox: 120, 120
and (BF16 up-projection) 119 of 120, all inside the limit. No task check separates the
settings that pass on perplexity from those that fail.

## Sharding (patch 0107)

- `VLLM_ML5_LATENT_UP_SHARD=1` splits the up-projection by its input. Each rank reads a
  quarter of the weight and adds its partial result to the shared experts' partial result
  before the all-reduce that is already there. No collective is added.
- Gain: 3.5% for one user, about 1% at four and sixteen. Prefill is unchanged.
- Accuracy is the same as the unsharded stack within the interval. The sum is the same;
  only its order changes.
- The drafter builds the same block and adds the two outputs itself, so 0107 patches it too.
  Without that hunk the engine fails on the first forward.
- Leaving the up-projection at BF16 (`VLLM_ML5_LATENT_DOWN=mxfp8` in place of
  `VLLM_ML5_LATENT`) changes neither speed nor accuracy. Once sharded, each rank reads a
  quarter of it, so its precision no longer matters to speed; and its 8-bit error was
  already too small to measure.
- Reply length fell by 10.1% [−17.6, −0.9] on the tool cases in the sharded 8-bit run. It
  is an alarm, not part of the rule. The BF16 variant shows +2.3% [−11.8, +16.1], so it
  looks like noise; worth a second look before adoption.

## 4-bit dense linears

How to turn it on: `--quantization-config '{"linear":"nvfp4"}'` with
`--kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a16":"b12x"}}'` and
`VLLM_ML5_TRUNK` unset. Linear attention and the latent projections join when
`VLLM_ML5_GDP=mxfp8` and `VLLM_ML5_LATENT=mxfp8` are set (those switches only pass the
quantisation config through). `ignore` takes layer-name patterns.

- **Two seams between vLLM and the vendored b12x had to be closed first** (0108, 0109):
  a helper that moved module, and a plan object without the attribute the packed-linear
  entry point reads. Neither is exercised by the 8-bit path.
- **Everything at 4 bits is the fastest decode measured here** (+24% for one user) and fails
  on both paths. Prefill also loses a third: above 80 rows the 4-bit kernel falls back to a
  slower one.
- **Keeping 8-bit copies for prefill would not rescue it.** The decode path alone is at
  +1.86%.
- **The largest gain and the loss both sit in linear attention.** By itself it gains about
  4 tokens a second for one user and takes the prefill path to +2.0%. The latent projections
  gain about 1. The trunk gains 1 to 4, depending on what else is at 4 bits.
- **Latent at 4 bits passes but buys nothing**: about 2% for one user, for 0.36 points more
  loss and 6.5% less prefill.

In the two per-group runs the 4-bit group is converted twice (to MXFP8, then to NVFP4),
because flags alone cannot do it in one step. That makes those two accuracy readings
slightly pessimistic. The margins are too wide for it to change either conclusion.

## Reading

- Under the 1% rule, 8 bits is the floor for the dense linears on this model. No 4-bit
  setting is worth serving.
- The best setting that passes is the sharded 8-bit stack: 51.5 / 119 / 242 tokens a second,
  prefill 2,319.
- A per-group patch (one-step 4-bit for a chosen group) and a two-copy scheme (4-bit for
  decode, 8-bit for prefill) are not worth writing as things stand.
- Task checks cannot see any of this. A setting at +3.3% perplexity passes all of them.
