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

Patch 0006 (b12x experts) could not run on the stock image: it passes `relu2_clamp_scale` to
b12x, and the b12x in FlashInfer 0.7.7 has no clamped ReLU². It is measured below with the
vendored b12x.

## RDMA all-reduce on the ring (0011 with 0103)

The vendored b12x (`image/flashinfer`) has an experimental neighbour-ring mode for its RDMA
all-reduce: each rank connects only its two neighbours, and on four ranks a BF16 sum is two
neighbour exchanges. Patch 0103 switches it on. Image `ring-roce`
(`B12X=cb71676c deploy/build-opt.sh "0102 0005 0011 0103" spark-m5f:ring-roce`), started with
`VLLM_ALLREDUCE_B12X_ROCE=1 VLLM_ALLREDUCE_B12X_ROCE_RING=1`.

**Without weights** (`deploy/probe.sh --numerics --benchmark --repeat 200` on that image): all
four ranks pass. Sums are exact, 200 repeats give one result eagerly and in a replayed graph,
and the probe reports ring mode with two rails. BF16 all-reduce in a replayed CUDA graph,
microseconds:

| Message | NCCL, merged profile | RDMA, ring mode |
|---|---|---|
| 11 KB (one token) | 79 | 17 |
| 45 KB | 100 | 25 |
| 180 KB | 131 | 47 |
| 2.9 MB | 391 | 366 (over 1 MiB it goes to NCCL) |
| 23 MB | 1590 | 1550 (NCCL) |

**With the model**, same method as the tables above:

| Setting | Image | 1 user, tok/s | 4 users | 16 users | Top-1 agreement | NLL change, nats/token | KL (top 20) | Retrieval |
|---|---|---|---|---|---|---|---|---|
| Draft head (from above) | `ring-dh` | 28.2 | 75.7 | 190.9 | 100.00% | 0.00000 | 0.000000 | 5 of 5 |
| + RDMA all-reduce, ring mode | `ring-roce` | 30.4 | 88.0 | 194.8 | 98.87% | +0.00401 | 0.001465 | 5 of 5 |

- **Faster at low load:** +8% for one user, +16% for four, +2% for sixteen. Prefill is
  unchanged (2,043 tok/s at 120K), as expected: large messages still use NCCL.
- **Not bit-identical.** The sum is taken in a different order with BF16 rounding at different
  points. Top-1 agreement and KL are the size of a reordering (compare 0009 above, and two
  runs of the stock engine); the NLL change is larger than those and on 796 positions cannot be
  told apart from either zero or a small real cost. It needs a larger evaluation set.
- It repeats: two captures are the same file. Mean acceptance 2.47. No error, timeout or
  traceback in the engine log.
- **It adds a spinning thread.** b12x's RDMA helper (`flare-roce`) keeps one CPU thread at 100%
  on every Spark. Before `deploy/cool.sh` moved it, the hottest sensor read 83 to 88 C on all
  four Sparks under sixteen users, where the three Sparks other than rank 0 read 70 to 76 C
  without it.
- This is the first full-model run of b12x's ring mode that we know of; its own README says
  ring serving under a model is unqualified. One hour of use is not a soak test.

## How many draft tokens

Image `ring-dh`, one request of 600 tokens, acceptance from the engine's counters:

| Draft tokens | 1 user, tok/s | 4 users | Tokens per step | Step time |
|---|---|---|---|---|
| 0 | 17.5 | 55.8 | 1.00 | 57.1 ms |
| 1 | 25.3 | 76.6 | 1.68 | 66.5 ms |
| 2 | 30.0 | 81.4 | 2.10 | 70.0 ms |
| 3 | 28.6 | 80.6 | 2.28 | 79.6 ms |

With three draft tokens the first is accepted 68% of the time, the second 38% and the third
22%. The third adds 9.6 ms to every step for 0.18 tokens, so two draft tokens are about 5%
faster than three for one user on these prompts. Why the third costs nearly three times what
the second does is not known.

## Everything that keeps full precision, together

Image `ring-fast` (`B12X=cb71676c deploy/build-opt.sh "0102 0005 0009 0011 0103"
spark-m5f:ring-fast`), started with `MTP=2 MTP_HEAD=nvfp4` and the two RDMA variables: the
quantised draft head, the small GEMM kernel, the RDMA all-reduce in ring mode, and two draft
tokens instead of three. No weight or activation is quantised.

| Setting | Image | 1 user, tok/s | 4 users | 16 users | Top-1 agreement | NLL change, nats/token | KL (top 20) | Retrieval |
|---|---|---|---|---|---|---|---|---|
| Reference, 3 draft tokens | `ring-det` | 25.0 | 73.6 | 181.0 | 100% | 0 | 0 | 5 of 5 |
| Draft head only | `ring-dh` | 28.2 | 75.7 | 190.9 | 100.00% | 0.00000 | 0.000000 | 5 of 5 |
| All four together | `ring-fast` | 32.1 | 90.2 | 206.8 | 98.12% | +0.00154 | 0.001554 | 5 of 5 |

- **+28% for one user, +23% for four, +14% for sixteen** over the reference, the same
  one-user speed as the MXFP8 trunk gives (32.0) without quantising anything.
- Two reorderings stacked move the top choice at 1.9% of positions; KL stays at the
  reordering size and the NLL change is small. It repeats (two captures identical). Mean
  acceptance 2.17 with two draft tokens.
- **Pinning the helper threads costs nothing:** after `deploy/cool.sh` moved them, including
  the RDMA helper, the speeds were 32.0 / 90.6 / 207.4.
- **Heat is the cost.** Twenty seconds into a sixteen-user load, before pinning, the hottest
  sensor read 93 C on rank 0 and 84 to 87 C on the others. The temperature under load with
  the threads pinned was not captured (the sample was taken after the load ended).

## The b12x expert kernel (0006)

Image `ring-b12x` (`B12X=cb71676c deploy/build-opt.sh "0102 0005 0006" spark-m5f:ring-b12x`),
started with `EXTRA_ARGS="--moe-backend b12x"`. The engine reports
`B12xExperts [w=mxfp4, a=mxfp8]` for all 37 expert layers: b12x quantises the activations
going into the experts to MXFP8 (W4A8), where Humming on this chip keeps them in BF16
(`a=none`, W4A16). So this is not the same-precision kernel swap it was expected to be.

| Setting | Image | 1 user, tok/s | 4 users | 16 users | Top-1 agreement | NLL change, nats/token | KL (top 20) | Retrieval |
|---|---|---|---|---|---|---|---|---|
| Draft head, Humming experts | `ring-dh` | 28.2 | 75.7 | 190.9 | 100.00% | 0.00000 | 0.000000 | 5 of 5 |
| Draft head, b12x experts | `ring-b12x` | 27.0 | 80.9 | 187.5 | 98.12% | +0.00488 | 0.002070 | 5 of 5 |

- **No gain for one user or sixteen** (-4% and -2%); +7% for four.
- **It does not repeat:** two captures of the same prompts differ. The repeatable mode here
  only covers Humming.
- The NLL change is the size of the MXFP8 trunk's. Mean acceptance 2.39.
- Not adopted. Whether W4A8 is closer to what Mistral's own engine computes on datacenter
  Blackwell than Humming's W4A16 is has not been checked.

Not measured here: task-level accuracy (these are per-token scores on six short prompts),
tool-call validity under the lossy settings, and retrieval beyond 120K with them.
