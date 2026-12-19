# Speed patches, one at a time

2026-12-19, four DGX Sparks in a ring, 3-token draft model, 1M context limit, repeatable mode
on (`VLLM_HUMMING_BATCH_INVARIANT=1`, see `2026-12-19-context-and-repeatability.md`), so every
row is compared with the reference exactly. Speed is `speed.py` at 600 tokens per request;
scores are `tools/logprob_compare.py` against `data/baseline/2026-12-19-repeatable.json` over
796 positions; retrieval is `tools/needle.py` at 120K tokens.

| Setting | Image | 1 user, tok/s | 4 users | 16 users | Top-1 agreement | NLL change, nats/token | KL (top 20) | Retrieval |
|---|---|---|---|---|---|---|---|---|
| Reference | `ring-det` | 25.0 | 73.6 | 181.0 | 100% | 0 | 0 | 5 of 5 |
| + quantised draft head (`MTP_HEAD=nvfp4`) | `ring-dh` | 28.2 | 75.7 | 190.9 | 100.00% | 0.00000 | 0.000000 | 5 of 5 |
| + MXFP8 trunk (`VLLM_ML5_TRUNK=mxfp8`) | `ring-opt1` | 32.0 | 83.7 | 186.6 | 97.61% | +0.00485 | 0.003158 | 5 of 5 |
| + MXFP8 linear attention (`VLLM_ML5_GDP=mxfp8`) | `ring-opt1` | 34.5 | 89.8 | 203.0 | 96.86% | +0.00913 | 0.005133 | 5 of 5 |

- **Draft head: free.** It changes what the drafter proposes, never what the model accepts,
  and the scores are identical at every position. Mean acceptance 2.38 tokens per step.
- **MXFP8 trunk: faster and measurably lossy.** One user gains 13%. Against the reference it
  changes the top choice at 2.4% of positions and costs 0.005 nats per token (about 0.5% in
  perplexity). For scale, two runs of the stock engine differ from each other at 1.5% of
  positions with no change in NLL (0.0006). Loading takes 164 s per rank instead of about 110,
  because the conversion runs on the CPU. 122 linears run on `B12xMxfp8LinearKernel` from the
  stock FlashInfer in the image. Mean acceptance 2.36.
- The published recipe reports 32 tok/s for these two steps together on a switch; the ring
  gives the same.
- **MXFP8 linear attention: as much loss again.** One user gains a further 8% and sixteen
  users 9%. Against the reference the top choice changes at 3.1% of positions and the cost is
  0.009 nats per token (about 0.9% in perplexity), roughly double the trunk alone. Against the
  trunk-only setting it changes 2.5% of positions and costs 0.004 nats. Mistral ships these
  projections in BF16 in both of its models, so this step has no reference to check against.
  Mean acceptance 2.37.
- **Overall:** 25.0 to 34.5 tok/s for one user (+38%) with both lossy steps; 28.2 (+13%)
  with nothing lossy. Every setting repeats bit for bit between two captures.

## The small GEMM kernel (0009), on its own

Image `ring-ll` (`deploy/build-opt.sh "0102 0005 0009" spark-m5f:ring-ll`): the draft-head
setting plus patch 0009, which moves the expert router (5632 x 512, BF16 weights, FP32 result)
to vLLM's `ll_bf16` kernel on SM12x. Same method as the table above.

| Setting | Image | 1 user, tok/s | 4 users | 16 users | Top-1 agreement | NLL change, nats/token | KL (top 20) | Retrieval |
|---|---|---|---|---|---|---|---|---|
| Draft head (from above) | `ring-dh` | 28.2 | 75.7 | 190.9 | 100.00% | 0.00000 | 0.000000 | 5 of 5 |
| + small GEMM kernel (0009) | `ring-ll` | 29.7 | 86.6 | 189.6 | 98.99% | -0.00172 | 0.001390 | 5 of 5 |

- **Faster at low load:** +5% for one user, +14% for four, no change at sixteen.
- **Not bit-identical, and not lossy in the usual sense.** No weight or activation loses
  precision; the kernel adds the same products in a different order, and a router score that
  rounds differently can pick a different expert. The distance from the reference (top choice
  differs at 1.0% of positions, KL 0.0014) is the same size as the distance between two runs of
  the stock engine (1.0 to 1.5%, KL 0.0010 to 0.0011, see the repeatability note), and the NLL
  change is slightly negative. On 796 positions that is not evidence of a difference in
  quality either way.
- It repeats: two captures are the same file. Mean acceptance 2.46.
- Largest single change in a log-probability: 0.45 nats.

Patch 0006 (b12x experts) was not measured: it passes `relu2_clamp_scale` to b12x, and the
b12x in the image's stock FlashInfer 0.7.7 has no clamped ReLU² support. It needs the recipe's
FlashInfer fork.

Not measured here: task-level accuracy (these are per-token scores on six short prompts),
tool-call validity under the lossy settings, and retrieval beyond 120K with them.
