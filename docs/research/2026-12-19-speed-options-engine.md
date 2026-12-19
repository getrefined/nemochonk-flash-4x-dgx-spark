# Speed options, engine side: what exists upstream that we do not use yet

Research finished 2026-12-19 for the options review. Scope: kernels and precision,
upstream activity since 2026-12-17, communication, long-context prefill, published numbers,
other engines. Splitting the model differently, speculation policy, smaller checkpoints and the
physical bound belong to the other two notes of this round.

Nothing here was run on the Sparks. Every claim is marked with where it comes from:

- **[pr]** stated in a pull request or issue, by its author, usually self-measured;
- **[code]** read in source at the URL given;
- **[card]** stated on a model card or repository README;
- **[ours]** measured by us, in `2026-12-19-speed-patches.md` or
  `2026-12-19-context-and-repeatability.md`;
- **[estimate]** arithmetic by us on the above. Not measured. Treat as a reason to test, not as
  a result.

GitHub was read through its API, Hugging Face through its public API with the client name
`generic-client/1.0`. Reddit refused the search client, so Reddit was not searched.

## 1. Findings that change decisions

1. **Mistral's reference engine runs the experts W4A8 on datacenter Blackwell and W4A16 on
   Hopper.** Both are reference numerics. The b12x expert kernel we set aside as "lossy"
   uses the datacenter-Blackwell activation format. Section 4.
2. **There is a third engine, and it already serves this model on four Sparks in a ring.**
   NVIDIA's Hyperflare ("Flare", Rust, Apache-2.0) with community recipes. A package published
   2026-12-19 reports 37.8 tok/s prose and 42.7 tok/s code for one user, 107.6 tok/s for four,
   and 2,822 tok/s prefill at 13.5K, on a four-Spark RoCE ring. Self-reported, on a
   configuration the recipe's own docs call unqualified. Sections 7 and 8.
3. **The b12x copy we already vendor contains SM120/SM121 kernels for this model's linear
   attention, sparse attention and indexer.** vLLM calls none of them. The same fork has since
   tuned them on a GB10. Section 2.4.
4. **Every BF16 linear in the trunk runs on cuBLAS.** vLLM has a faster small-batch BF16 path
   (skinny GEMM) keyed by exact weight shape, and no entry matches this model's shapes on any
   chip. A GB10 measurement on a comparable weight shows cuBLAS 1.1 to 1.5 times slower than a
   tensor-core GEMV. This is the largest untested full-precision lever in our half. Section 5.1.
5. **A lossless 12-bit packing of BF16 weights exists as an open pull request, measured on a
   GB10:** 25% fewer bytes, bit-exact weights, 1.3 to 1.4 times faster than a BF16 GEMV on the
   output head. Section 5.2.
6. **The two linear-attention decode kernels are easy to port and worth little here.** Both are
   plain Triton with no capability gate. Expect +2 to +5% for one user, because our step is 57
   to 80 ms and they save one to three milliseconds. Section 3.
7. **On SM121 the fused decode preparation is also off**, for the same reason the fast decode
   kernel is off. It can be re-enabled together with item 6. Section 3.4.
8. **The switch will not make small all-reduces faster, but it should remove the spinning
   thread.** Our ring RDMA path is at 17 us for one token; the published one-shot path on a
   switch is 13 us, about 0.5 ms per step. The RDMA helper spins by design in ring mode and
   parks in direct (all-peer) mode. Section 6.2.
9. **The MXFP8 trunk was scored on a different kernel path than sixteen users would run**, and
   the path it was scored on has an open silent-wrong-result bug in the FlashInfer release in
   our image (seen on SM120 only). Section 5.4.
10. **With draft tokens on, the experts are a much larger share of the bytes than 12%**, and at
    sixteen users they are nearly all of the step. Section 5.6. This is arithmetic, not a
    profile.

## 2. Upstream activity since 2026-12-17

### 2.1 vllm-project/vllm

The model directory was renamed from `mistral_large5` to `mistral5` on 2026-12-19
(https://github.com/vllm-project/vllm/pull/75716). Patches written against the old path need
the path changed.

| PR / issue | State on 12-19 | What it is | What it would give us |
|---|---|---|---|
| [#75326](https://github.com/vllm-project/vllm/pull/75326) | merged 12-18 | The model (Nano and Flash) | Already our base |
| [#75716](https://github.com/vllm-project/vllm/pull/75716) | merged 12-19 | Rename to `mistral5` | Path change only |
| [#75682](https://github.com/vllm-project/vllm/pull/75682) | open, by a maintainer | Nano on DGX Spark as a verified recipe; removes the dead sparse-attention capability check | Our patch 0002 becomes unnecessary. States the GB10 serving default of 2,048 batched tokens, and that `expandable_segments:True` cuts a 15.8 GB prefill memory growth to 0.6 GB (we already set it) |
| [#75713](https://github.com/vllm-project/vllm/pull/75713) | open, 6 lines | `compute_logits_local`, so `--enable-batch-sharded-sampling` works for this model | Each rank samples its own requests instead of all-gathering full-vocabulary fp32 logits. Tested on Flash at TP8 on eight Sparks: +6.4% drafted steps/s at 4 users, +14.4% at 8 **[pr]** |
| [#71733](https://github.com/vllm-project/vllm/pull/71733) | open | Under batch-sharded sampling, verify greedy batches from the target argmax | 16 bytes per row instead of a vocabulary row; +10.2% at 16 users on two PCIe cards, greedy only **[pr]** |
| [#75384](https://github.com/vllm-project/vllm/pull/75384) | open | b12x before CUTLASS for MXFP8 linears on SM12x | Our patch 0004 |
| [#75378](https://github.com/vllm-project/vllm/pull/75378) | open | Quantised draft head with an fp32 target head | Our patch 0005 |
| [#75337](https://github.com/vllm-project/vllm/pull/75337) / [#75335](https://github.com/vllm-project/vllm/issues/75335) | open | Workaround for wrong values from the b12x MXFP8 GEMM at 8 rows or fewer | Matters only with the MXFP8 trunk. Section 5.4 |
| [#75503](https://github.com/vllm-project/vllm/pull/75503) | open, draft | SM12x default split-K for `ll_bf16`, all router shapes | Small tuning on top of our patch 0009; author expects "small but positive" |
| [#75615](https://github.com/vllm-project/vllm/pull/75615) | open | `ll_fp32w` router GEMM on SM12x | For FP32-weight routers. Ours is BF16 weights, so not applicable as written |
| [#75563](https://github.com/vllm-project/vllm/pull/75563) | open | Fixes three sm_120/sm_121 capability gates | Correctness for MXFP4/MXFP8 linear selection; no speed |
| [#75718](https://github.com/vllm-project/vllm/pull/75718) | open | The draft layer fed its shortcut MoE the wrong residual | Nano only. The PR says "not Flash", and Flash's `params.json` has no `mtp.shortcut_moe`. No gain for us |
| [#75369](https://github.com/vllm-project/vllm/pull/75369), [#75372](https://github.com/vllm-project/vllm/pull/75372) | open, draft | Host offload of sparse-attention KV rows (HiSparse) | Memory: planned GPU KV per request at 1M context 7.75 to 1.68 GiB for Flash at TP8. Not a speed change |
| [#75680](https://github.com/vllm-project/vllm/pull/75680), [#75355](https://github.com/vllm-project/vllm/pull/75355) | open | FlashMLA sparse-attention kernels and fast-math | SM100 only. 1 to 3% there |
| [#69595](https://github.com/vllm-project/vllm/pull/69595) | open | Split very tall FP8 / NVFP4 GEMMs into row chunks on GB10 | TTFT -39% at 8,192 batched tokens on another model. Applies to CUTLASS FP8/NVFP4 kernels, not to BF16 or b12x. Evidence that tall GEMMs have a cliff on this chip |
| [#72813](https://github.com/vllm-project/vllm/pull/72813) | open | Zero-copy RDMA communicator for two Sparks | Two ranks only. All-reduce 33.6 to 6.4 us at 4 KiB **[pr]** |
| [#71554](https://github.com/vllm-project/vllm/pull/71554) | open, draft | int8 / int6 quantised all-reduce for large messages | ROCm only. Section 6.4 |
| [#72826](https://github.com/vllm-project/vllm/pull/72826) | open | Keep the latest recurrent-state checkpoint of running requests | Prefix-cache hit rate on hybrid models under memory pressure |
| [#75643](https://github.com/vllm-project/vllm/issues/75643) | open RFC | Exact output head by certified candidate pruning | Section 5.5 |

Searched and found nothing: an upstream copy of the fork's pull requests 21 or 15; any change to
multi-node (`--nnodes`) tensor parallelism for this model; any Flash-on-Spark recipe.

### 2.2 mistral/Mistral5-NemoChonk-Preview (the fork)

Still one commit (`16916ca8`, 2026-12-17). No maintainer has merged or answered any community
pull request. https://github.com/mistral/Mistral5-NemoChonk-Preview/pulls

New since our sweep: an SM120 validation comment on issue 14, and pull request 32 closed as a
duplicate of 7. Nothing for SM121 or multi-node.

### 2.3 flashinfer-ai/flashinfer

| PR / issue | State | What it is | Relevance |
|---|---|---|---|
| [#11043](https://github.com/flashinfer-ai/flashinfer/pull/11043) | open | b12x MXFP8 A16 GEMM "silently returns wrong values on SM120"; builds the scale factor with integer ops | Section 5.4 |
| [#11027](https://github.com/flashinfer-ai/flashinfer/issues/11027) | open | Request: Gated DeltaProduct on SM120/SM121 | States the Cake kernel's capability list: (9,0), (10,0), (10,3), (10,7) |
| [#11030](https://github.com/flashinfer-ai/flashinfer/pull/11030) | open | Experimental Triton GDP **prefill** backend for SM12x | Eager only, SM121 "eligible but untested", "no serving speedup is claimed" |
| [#11021](https://github.com/flashinfer-ai/flashinfer/pull/11021), [#11092](https://github.com/flashinfer-ai/flashinfer/pull/11092), [#10771](https://github.com/flashinfer-ai/flashinfer/pull/10771) | merged / open / merged | Cake GDP for SM103a, SM107a, SM100a; fused conv + replay decode | Datacenter chips only |
| [#10906](https://github.com/flashinfer-ai/flashinfer/issues/10906) | open | `mm_mxfp8` picks b12x at every row count; cuDNN is up to 1.89 times faster at 4,096 rows on SM121 | Prefill with an MXFP8 trunk |
| [#10975](https://github.com/flashinfer-ai/flashinfer/issues/10975), [#11024](https://github.com/flashinfer-ai/flashinfer/pull/11024) | open | b12x dense GEMM re-reads the larger operand; choosing tile order cuts DRAM traffic up to 3.6 times on GB10 | Same |
| [#11047](https://github.com/flashinfer-ai/flashinfer/pull/11047) | open | Selective-refinement vocabulary head | SM100 only |
| [#11054](https://github.com/flashinfer-ai/flashinfer/pull/11054) | open | SM120 tensor-parallel MoE with the final collective fused into the kernel | Same-host PCIe only, NVFP4, no clamped activation |
| [#6915](https://github.com/flashinfer-ai/flashinfer/pull/6915) | open since 10-21 | b12x RoCE collectives and neighbour-ring transport into upstream | Upstream's copy stays behind the fork's |
| [#9352](https://github.com/flashinfer-ai/flashinfer/issues/9352) | open | RoCE proxy thread: wait with WFET instead of spinning | Heat. The fork merged it on 12-11 and our vendored copy has it, **but ring mode never uses it** (6.2) |

### 2.4 local-inference-lab/flashinfer (where b12x is developed)

`lukealonso/b12x` redirects to `local-inference-lab/b12x`, which is archived: "b12x development
has moved to FlashInfer" (https://github.com/local-inference-lab/b12x).

Our vendored commit `cb71676c` (12-17) is the tip of the branch merged as fork pull request 588,
"add SM120 GDP kernels, W4A8 clamped_relu2 MoE, and FP8 block-128 QSA"
(https://github.com/local-inference-lab/flashinfer/pull/588). So the archive in
`image/flashinfer` already holds:

- `b12x.sequence.gdp_prefill` and `gdp_decode`: this model's linear attention, three Householder
  steps, FP32 state, optional decay lower bound, speculative verify and commit;
- `b12x.attention.qsa` with selection width 2,048 and per-128 FP8 KV, and a top-2,048 indexer;
- `b12x.gemm.bf16_gemv`: a tensor-core BF16 GEMV.

Pull request 588 says of all of it: "SM121 (GB10) hardware execution was not run".

Fork `main` is 43 commits past `cb71676c` (compare view:
https://github.com/local-inference-lab/flashinfer/compare/cb71676c...main). The ones for this
model on this chip:

| Fork PR | Merged | What changed | Reported on GB10 **[pr]** |
|---|---|---|---|
| [#613](https://github.com/local-inference-lab/flashinfer/pull/613) | 12-19 | SM121 defaults for GDP prefill (8 MiB window, fits the 24 MiB L2) and wide-window decode | Prefill kernel 4 to 19% faster, 30 of 30 cases; decode verify 1 to 14% faster |
| [#612](https://github.com/local-inference-lab/flashinfer/pull/612), [#611](https://github.com/local-inference-lab/flashinfer/pull/611) | 12-19 | SM121 thresholds for the clamped-activation expert kernel, decode and prefill | Up to 1.48 times per call, 21 of 21 cases |
| [#598](https://github.com/local-inference-lab/flashinfer/pull/598), [#600](https://github.com/local-inference-lab/flashinfer/pull/600), [#558](https://github.com/local-inference-lab/flashinfer/pull/558) | 12-18 | Tiny-decode path for the clamped activation up to 8 rows; 48-SM tuning | Measured on SM120: 8-row call 941 to 205 us; Nano end to end +1.6 to +5% |
| [#615](https://github.com/local-inference-lab/flashinfer/pull/615), [#599](https://github.com/local-inference-lab/flashinfer/pull/599) | 12-19, 12-18 | Top-2,048 indexer on SM121 | Not read in detail |
| [#614](https://github.com/local-inference-lab/flashinfer/pull/614), [#609](https://github.com/local-inference-lab/flashinfer/pull/609) | 12-19 | SM121 MXFP8 GEMV / decode crossover tuning | Not read in detail |
| [#607](https://github.com/local-inference-lab/flashinfer/pull/607) | open | Lossless 12-bit BF16 packing with a tensor-core GEMV | Section 5.2 |

The RoCE transport did not change between `cb71676c` and `main`: its last commit is fork pull
request 354 of 12-16 (file history:
https://github.com/local-inference-lab/flashinfer/commits/main/flashinfer/experimental/b12x/comm/roce).

### 2.5 vllm-project/humming

No commit since 2026-12-16 (release 0.1.21.post1). Nothing touches this model or SM121.
https://github.com/vllm-project/humming/commits/main

Open and relevant:

- [#288](https://github.com/vllm-project/humming/pull/288): store MXFP4 group scales as 2- or
  4-bit codes. The scales are 5.9% of our expert bytes (`data/flash-tensor-groups.txt`), so
  this is a few percent of expert traffic at most **[estimate]**.
- [#31](https://github.com/vllm-project/humming/issues/31): the stream-K reduce for indexed
  MXFP4 with 8-bit activations accumulates through the BF16 output and loses precision. Same
  code area as the repeatability lead in our note of 12-19.
- [#273](https://github.com/vllm-project/humming/issues/273): an offer of two SM121 switches
  (batch-invariant tiles, PDL off) as pull requests. Unanswered.

## 3. The fork's two linear-attention decode kernels (pull requests 21 and 15)

### 3.1 What they do

| | Pull request 21 | Pull request 15 |
|---|---|---|
| URL | https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/21 | https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/15 |
| State | open, no review | open, no review |
| Size | +115 / -17, 3 files | +1,056 / -31, 3 files (351-line kernel, 682-line test) |
| Replaces | `compute_log_decay` and the beta sigmoid: 7 to 9 small kernels per layer and step | FLA's recurrent kernel plus the Householder expansion around it: 19 or 20 kernel launches per layer and step |
| With | One Triton kernel, `gdp_gates` | One Triton kernel, `fused_recurrent_gdp_decode`, which keeps the state in FP32 registers across the three Householder steps and the speculative window, and computes the gates itself |
| Also covers | Prefill chunks on the FLA path | Decode and speculative verify only |

### 3.2 What they gate on

Neither kernel has a capability check. Both are plain Triton **[code]** (the diffs at the URLs
above). They take effect wherever FlashInfer's "Cake" kernel does not run the layer. Cake needs:

- compute capability (9,0), (10,0), (10,3) or (10,7)
  (https://github.com/flashinfer-ai/flashinfer/issues/11027);
- FP32 state, 128-wide keys, 64-wide values, equal key and value head counts;
- for Flash, a FlashInfer build whose kernel accepts `decay_lower_bound`

(`_cake_supports_windows` in
https://github.com/vllm-project/vllm/blob/main/vllm/models/mistral/mistral5/nvidia/gdp.py).

On SM121 the first condition fails, so every decode goes to FLA and both pull requests apply.
Pull request 15 names Flash's `decay_lower_bound` as a case it covers.

### 3.3 What the authors report

- **21:** the gate kernels were "about 4-5 % of GPU time" in a decode profile on SM120. Nano,
  one RTX PRO 6000, MTP 4: +8% at one user, +5% at four, +2% at sixteen, with three other
  speed-ups already applied. Not measured on the stock path.
- **15:** kernel level on an L4 at 8 sequences: 19 launches to 1, 55.6 to 14.6 us; with a
  4-token window 110.5 to 39.9 us. Nano served on an A100: 94.7 to 106.5 tok/s at one user
  (1.12 times), 1.07 to 1.11 times at 4 to 16. Largest change in a greedy log-probability
  0.015 and 0.025 on two short prompts; bit-exact between eager and CUDA-graph replay.
- Neither was run on SM121, on Flash, or across nodes.

### 3.4 How hard a port looks, and what it is worth here

Easy. Python and Triton only, three files each, nothing compiled. Points to handle:

1. The diffs are against `mistral_large5/` at the fork's commit. Upstream is now `mistral5/`.
2. They collide in `_decode`: 15 removes the `_gates` call that 21 rewrites. Apply 15, then
   keep 21 for the prefill path only.
3. Tile choice in 15 is by SM count and was tuned on wide GPUs. With 10 local heads on a
   48-SM GB10 it picks the small tile for one sequence only. Needs a sweep.
4. Triton compiles on first use. Add the shapes to the warm-up so the first request does not
   pay for it.
5. **A second gate is tied to Cake.** `_use_fused_decode_prep` requires
   `(1 + num_spec) in self.cake_windows`. On SM121 that set is empty, so `gdn_decode_prep`
   (the fused causal conv and decay/beta projection, itself plain Triton) never runs and the
   layer does the conv, the projection and the gates as separate launches **[code]** (same
   file as above, and `gdp_decode_prep.py` beside it). With pull request 15 as the consumer,
   that gate can be widened. Nobody has published this; the stride contract between the two
   kernels must be checked.

Expected gain **[estimate]**: on the A100 the saving was about 1.1 ms per step over 32 layers,
or 35 us a layer. Flash has 40 such layers, so 1.4 ms per step, perhaps 2.5 ms with the
preparation fused as well. Our step is 67 to 80 ms. That is **+2 to +4% for one user**, less
at sixteen. Output: not bit-identical (the state stays in FP32 across the three updates; no
precision is removed). Effort: one to two days including the sweep and a repeatability
capture. Risk: low. Does not need the switch.

The alternative with more behind it is the b12x `gdp_decode` already in our archive (2.4): one
launch for verify, 18.5 us at 24 heads and width 6 on a GB10 **[pr]**
(https://github.com/local-inference-lab/flashinfer/pull/613). It needs a wrapper that maps
vLLM's state pool and per-token slots onto its verify and commit calls. That is days to a week
and is how Hyperflare runs the layer.

## 4. Activation precision of the experts

**On datacenter Blackwell the reference engine runs MXFP4 weights with MXFP8 activations
(W4A8). On Hopper it runs the same weights with BF16 activations (W4A16).**

- The fork's SM100/SM103 expert class is titled "ML5's non-gated MXFP4 x MXFP8 experts on
  FlashInfer CuTe-DSL". It accepts only `(kMxfp4Static, kMxfp8Dynamic)`, calls the kernel with
  `quant_mode="w4a8"` and asserts "ML5 CuTe experts require MXFP8-quantized inputs" **[code]**
  https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/vllm/models/mistral/mistral_large5/nvidia/flashinfer_cutedsl_mxfp4_moe.py
- The fork's loader says "serve them as MXFP4 x MXFP8"; its Blackwell method sets
  `activation_quant_key = kMxfp8Dynamic`; its Hopper method passes
  `activation_quant_key=None` **[code]**
  https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py
- Upstream describes its Blackwell backend as "FlashInfer's CuTe-DSL MXFP4 x MXFP8 experts"
  and reports GSM8K 0.976 for Flash on four B300 (W4A8) and 0.973 on four H200 (W4A16), with
  run-to-run noise of about 0.4 points **[pr]** https://github.com/vllm-project/vllm/pull/75326
- The model card: "Trained with the Muon optimizer (AdamW for the GDP router) at MXFP8
  precision." It gives no speed figures **[card]**
  https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview

What follows:

- Humming's W4A16 on our Sparks matches the Hopper reference. b12x's W4A8 matches the
  datacenter-Blackwell reference **in format**. Neither is a lossy departure by itself.
- Our measured gap between them (NLL +0.0049, top-1 98.1%) is a distance between two
  references plus b12x's run-to-run variation. It is not evidence that W4A8 is worse.
- Not checked: whether b12x rounds and scales MXFP8 activations the same way as FlashInfer's
  CuTe-DSL kernel.

A flags-only test separates the two questions. Upstream has
`--quantization-config '{"moe":{"activation":"mxfp8"}}'`, and the Humming rule refuses an
explicit MXFP8 request only on Hopper **[code]**
(`_humming_lacks_activation` in
https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/oracle/mxfp4.py).
On SM121 that should give Humming W4A8, which is repeatable with our patch 0102. If it scores
like b12x did, the gap is the activation format. If it scores like the reference, the gap was
the b12x kernel. Untested; Humming's W4A8 path with this activation on SM121 may not exist.

## 5. Kernels and precision: options

Byte budget used below, per rank and per step, full-precision setting, two draft tokens (three
verified rows) **[estimate]** from `data/flash-tensor-groups.txt`:

| Read | GiB per rank | Share |
|---|---|---|
| Sharded BF16 trunk linears | 5.9 | 54% |
| Replicated BF16 linears (latent down / up projection, router), read whole by every rank | 1.35 | 12% |
| Output head shard | 0.69 | 6% |
| Experts, 3 rows x 10 experts x 36 layers | 2.9 | 27% |
| Total | 10.9 | |

### 5.1 A small-batch BF16 kernel for the trunk (skinny GEMM plans, or b12x `bf16_gemv`)

- **Mechanism.** vLLM runs unquantised BF16 linears through a CuTe-DSL skinny GEMM when a
  measured plan exists for the device capability, the exact local `(N, K)` shape and the token
  count; "other token counts use `F.linear`" **[code]**
  https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py
- The SM121 table holds seven shapes, "measured on GLM-5.3-Flash local shapes at TP=2". All
  have K of 1,024 to 8,192. Flash's local K is 5,632, 1,792, 640 or 1,536. No entry matches, and
  the string 5632 does not occur in the file, for SM121 or for SM100/SM103. So all 7.9 GiB of
  BF16 per rank goes through cuBLAS.
- **Evidence it matters on this chip.** GB10, cold cache, 262,144 x 3,072 BF16: cuBLAS 9.58 ms
  at one row and 7.06 ms at sixteen; b12x `bf16_gemv` 6.48 ms and 7.06 ms **[pr]**
  https://github.com/local-inference-lab/flashinfer/pull/607. cuBLAS is worst at one row.
  Fork pull request 25 measured the skinny GEMM against `F.linear` on SM120 at four rows:
  1.18 times on an 18,432 x 3,072 weight, 1.5 to 2 times on small ones
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/25
- **Expected gain [estimate].** BF16 is 73% of the bytes. If these GEMMs get 1.1 to 1.3 times
  faster at three or four rows, the step shortens 6 to 17%. Take **+5 to +12% for one user**,
  about half that at four, near zero at sixteen. Our own 0009 result (+5% from one small
  layer type) points the same way.
- **Output.** Reordering only. Same weights, same precision, different summation order.
- **Effort.** Two to four days: sweep configurations per shape and row count on one Spark
  under CUDA-graph replay, add the table. The harness is
  `tests/kernels/test_bf16_skinny_gemm.py` upstream. The alternative, a vLLM linear kernel
  over b12x `bf16_gemv`, needs no sweep but more wiring.
- **Risk.** Low. Plans that lose to cuBLAS are simply not listed.
- **Switch.** No.

### 5.2 Lossless 12-bit packing of BF16 weights (BF12 + CSR)

- **Mechanism.** BF16 weights use about 15 exponent values. Store sign and mantissa in 8 bits
  and a 4-bit exponent index, with the 0.02% outliers in a sparse table. The kernel rebuilds
  each BF16 value in registers. 12.02 bits per weight, "100% bit-exact weight reconstruction"
  **[pr]** https://github.com/local-inference-lab/flashinfer/pull/607 (open, 12-19).
- **Measured on a GB10 [pr]:** 1.31 to 1.40 times faster than b12x's BF16 GEMV at 1 to 64
  rows on output-head shapes, 1.38 to 2.03 times faster than cuBLAS; 1.05 to 1.08 times at
  128 rows. The recipe that uses it for Nano's head saves 1.5 ms of a 6.6 ms head call
  https://github.com/local-inference-lab/hyperflare-recipes/pull/552 (open).
- **Fits our shapes?** It needs N divisible by 16 and K divisible by 128. Flash's local K
  values (5,632, 1,792, 640, 1,536) all are **[estimate from the tensor inventory]**.
- **Expected gain [estimate].** Up to 25% fewer bytes on 73% of the traffic: **+8 to +18% for
  one user** if applied to every BF16 linear, on top of 5.1's kernel change (it replaces it).
  Applied to the head alone: about +1%.
- **Output.** Weights bit-identical. Logits differ by summation order (relative L2 about
  1.7e-7 reported). Reordering only.
- **Effort.** One to two weeks: the kernel is a GEMV for up to 128 rows, lives in an unmerged
  fork branch, has been exercised on head shapes only, and needs a vLLM linear kernel plus
  load-time packing. Prefill would stay on the BF16 path.
- **Risk.** Medium. New code, one author, two days old. Exponent coverage was measured on
  Nano's head and one projection, not on Flash's trunk.
- **Switch.** No.

### 5.3 The b12x expert kernel again, at the fork's current head

- Since our test at `cb71676c` the fork added a tiny-decode path for this activation up to 8
  rows and tuned it for 48 SMs (2.4). Our result then: -4% at one user, +7% at four.
- **Expected gain:** unknown. SM120 reports are +1.6 to +5% end to end on Nano.
- **Output.** W4A8: the datacenter-Blackwell format (section 4). Runs did not repeat.
- **Effort.** Hours: rebuild the archive at fork `main`, rerun the existing image recipe.
- **Risk.** Low to try. The package is 43 commits of unreviewed change; redo the read-through
  in `image/flashinfer/README.md` for the diff.
- **Switch.** No.

### 5.4 The MXFP8 trunk: two caveats on what we measured

- b12x runs MXFP8 linears "planned for 8 rows or fewer with BF16 activations (A16)" and
  quantises activations above that **[pr]** https://github.com/vllm-project/vllm/pull/75337.
  Our scores were taken one request at a time (three or four rows), so they describe W8A16.
  Three or more users put the same layers on W8A8. That path's loss is not in our table.
- In FlashInfer 0.7.7, the version in our image, the A16 path "sometimes returns wrong values
  for a whole CTA, with no error, NaN or crash" on an RTX 5090. About 30 of 9,000 calls in
  the reporter's workload. Not reproduced outside serving; hardware cause unknown; SM121 not
  tested **[pr]** https://github.com/flashinfer-ai/flashinfer/pull/11043. The fix costs
  0.18 us per call.
- Action if the MXFP8 trunk is ever adopted: carry the one-function fix, and score at eight
  or more concurrent rows as well.

### 5.5 The output head

The head is 6% of the bytes per rank **[estimate]**, so every head option is capped near that.

- Lossless 12-bit packing: 5.2.
- Exact candidate pruning: a 5-bit screening pass, certified bounds, then BF16 on the
  survivors. vLLM RFC with a plugin, GB10 +16 to +27% on an 8B model where the head is a far
  larger share, 744 of 744 sequences token-identical **[pr]**
  https://github.com/vllm-project/vllm/issues/75643. FlashInfer has an SM100-only kernel of
  the same idea (https://github.com/flashinfer-ai/flashinfer/pull/11047). For us: at most
  +4%, weeks of work. Not recommended now.
- Batch-sharded sampling: 6.3.

### 5.6 Why draft tokens cost what they cost, and what limits sixteen users

Arithmetic only **[estimate]**, offered because it changes which options matter.

- Each verified row routes to its own ten experts per layer. One row reads 0.98 GiB of expert
  weights per rank; three rows read up to 2.9 GiB, four up to 3.9 GiB.
- So an extra draft token should cost about 5 ms of expert reads at 200 GB/s, plus the draft
  pass itself. Against that, the measured 9.5 ms for the first and 9.6 ms for the third draft
  token look normal, and the 3.5 ms for the second is the odd one. The fork's GB10 numbers
  for this expert shape show a call 30 to 45% cheaper when rows share experts
  (https://github.com/local-inference-lab/flashinfer/pull/612), which is one candidate
  explanation. A profile would settle it.
- At sixteen users with two drafts there are 48 rows and 480 expert picks per layer. With
  uniform routing about 61% of the 512 experts are touched: 31 GiB per rank per step, about
  165 ms at 200 GB/s. Our measured step at sixteen users is about 168 ms (206.8 tok/s at
  2.17 tokens per step). **Sixteen-user throughput is, to first order, expert bytes.**
- Consequences: at sixteen users trunk and communication options barely register (as
  measured); fewer verified rows per accepted token helps directly; and more concurrent
  requests per step should raise total throughput, because distinct experts grow slower than
  rows (about 85% touched at 96 rows).

## 6. Communication

### 6.1 How many reductions a step has

Read from upstream `model.py` and `moe.py` **[code]**, not counted on the device: with the
fused path off (our case), one all-reduce per mixer (52), two per MoE block (36 x 2: the
routed experts in the 1,536-wide latent space, before the latent norm, and the shared expert
at full width) and one per dense block (4). **128 per step.** The two per MoE block cannot be
merged without changing the maths: the norm sits between them.

At one user **[ours, estimate]**: 128 x 79 us = 10 ms on NCCL, 128 x 17 us = 2.2 ms on the
ring RDMA path. That matches the 8% we measured. **About 2 to 3 ms of communication is left in
a 68 ms step.** Every further communication option for one user is capped near 4%.

### 6.2 What a switch changes

| | Ring, RDMA **[ours]** | Switch, one-shot RDMA **[card]** |
|---|---|---|
| One token (11 KB) | 17 us | 13.2 us |
| Four tokens (45 KB) | 25 us | 27.3 us |

Switch figures: https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark/blob/HEAD/docs/NOTES.md

- For small messages the switch saves about 4 us x 128 = 0.5 ms per step, under 1%, and
  nothing at four rows.
- What a switch does change: NCCL can use any algorithm (the batch-invariant tree works);
  every pair has a direct path for large prefill messages; other layouts become possible.
- **It changes the heat.** In our vendored proxy the idle wait parks the core (WFET) only on
  "mesh transports". "The ring transports (whose idle loop also forwards neighbors' mailbox
  traffic that never touches the doorbell line) ... keep the spin", and `roce_wfe_eligible`
  requires `c->ring == NULL` **[code]** (`comm/roce/_roce_proxy.c` in
  `image/flashinfer/b12x-cb71676c.tar.gz`). That is the 100% thread we measured at 83 to 93 C.
  On a switch, with the direct transport, it should park. The upstream request reports the
  wall-power effect on two Sparks (https://github.com/flashinfer-ai/flashinfer/issues/9352).
- b12x plans a hybrid: on Sparks "whose first port joins a switch and whose second port is
  cabled to one partner", the partner's traffic uses the cable and the rest the switch. Its
  README reports a 16 MiB two-shot at 206.8 Gb/s per rank with switch and cables against
  190.8 Gb/s over the switch alone, and notes that the two functions behind one PCIe x4 link
  share its bandwidth **[code/README]**
  https://github.com/local-inference-lab/flashinfer/blob/main/flashinfer/experimental/b12x/comm/roce/README.md
  **So keep two of the ring cables when the switch arrives.**
- The same README: multi-hop ring and relay on three or four nodes remains unqualified for
  the current proxy revision.

### 6.3 Options

| Option | Mechanism | Expected gain here | Output | Effort | Risk | Switch |
|---|---|---|---|---|---|---|
| Batch-sharded sampling ([#75713](https://github.com/vllm-project/vllm/pull/75713)) | Each rank samples its own requests; no full-vocabulary gather. Today every verify gathers 1 MiB of fp32 logits per row to all ranks | One user about +1% **[estimate]**; sixteen users +3 to +8% **[estimate]**, from the TP8 report of +14% at 8. Hyperflare measured the same gather at 7.0 to 7.7% of a speculative step on two PCIe cards ([recipes #535](https://github.com/local-inference-lab/hyperflare-recipes/pull/535)) | Upstream's test asserts outputs and log-probabilities match the replicated path. Not checked for this model | Hours: 6 lines and a flag | Low. NCCL allocates P2P buffers for the exchange ([#75363](https://github.com/vllm-project/vllm/issues/75363)); on a ring the all-to-all must be checked to stay on neighbour links | No, but simpler with one |
| Large messages through b12x instead of NCCL | Our patch 0011 caps the RDMA path at 1 MiB (`VLLM_ALLREDUCE_B12X_ROCE_MAX_BYTES`) and sets no `pipe_bytes`. The vendored b12x has pipelined two-shot and, on a closed four-rank ring, one-hop reduce-scatter and gather kernels for 256 KiB and up | Prefill: all-reduce is about 17% of a chunk on NCCL at our measured 14.5 GB/s **[estimate]**. If b12x doubles the rate, +5 to +8% prefill. Sixteen-user decode messages are 540 KB: a few percent | Reordering only (the ring kernels round hop by hop; two-shot rounds once) | One to two days | Medium: the README calls ring serving unqualified; our one-hour run covered small messages only | No |
| Hide the reductions (PDL, side stream) | Start the next kernel's weight preload before the all-reduce lands; run the shared expert while the routed reduce is in flight. Community patches claim it for SM121 (https://github.com/ericlewis/spark-nemochonk); Hyperflare does it natively | Not isolated by anyone. Capped by 6.1 at about 3% for one user | None | Days | Medium: ordering bugs of exactly this kind are what FlashInfer keeps fixing ([#10745](https://github.com/flashinfer-ai/flashinfer/pull/10745)) | No |
| Proxy thread waits instead of spinning | WFET wait on aarch64 ([fork #334](https://github.com/local-inference-lab/flashinfer/pull/334), in our archive). Used by the direct transport only; ring mode always spins (6.2) | No speed. Removes the 100% core that cost us about 10 C | None | None once on the direct transport; check with `B12X_ROCE_DEBUG` | Low | **Yes** |
| Sequence-parallel residual | Keep the residual streams sharded during prefill; gather inputs, reduce-scatter outputs. Upstream has it for SM100 with NVLink multicast only (`sp_residual.py`) | Unknown. Saves three quarters of the wide-residual reads and writes during prefill | Reordering only | Weeks: needs a RoCE reduce-scatter kernel path | High | No |

NCCL settings for two to four nodes: the only published guidance found is a draft docs page
for PCIe boxes recommending `NCCL_ALGO=Ring NCCL_PROTO=LL,Simple`
(https://github.com/vllm-project/vllm/pull/70871). Nothing found for RoCE rings beyond what we
already run.

### 6.4 Published work

| Work | What it shows | Use to us |
|---|---|---|
| Singhania et al., "Understanding and Improving Communication Performance in Multi-node LLM Inference" (earlier title "LLM Inference Beyond a Single Node"), https://arxiv.org/abs/2511.09557 | A hierarchical all-reduce on NVSHMEM, 1.9 to 3.6 times lower latency than NCCL for 128 KB to 2 MB; up to 1.72 times lower batch latency for a 405B model in decode-heavy multi-node runs | Confirms that inter-node latency, not bandwidth, sets small-message cost. Supercomputer interconnects; four small nodes not covered |
| Li et al., "Flash Communication", https://arxiv.org/abs/2412.04964 | Low-bit quantised all-reduce payloads with a two-step all-reduce; over 3 times faster intra-node communication, 2 times lower TTFT, "nearly no" accuracy loss | Lossy. Targets large (prefill) messages on bandwidth-limited links |
| Hansen-Palmus et al., "Communication Compression for Tensor Parallel LLM Inference", https://arxiv.org/abs/2411.09510 | 3.5 to 4.5 times compression of selected activations, up to 2 times lower TTFT | Same |
| Dong et al., "Towards Low-bit Communication for Tensor Parallel LLM Inference", https://arxiv.org/abs/2411.07942 | About 4.2 bits per value with outlier features kept in BF16 | Same. Abstract not re-read by us; from a search summary |
| vLLM [#71554](https://github.com/vllm-project/vllm/pull/71554) (draft, ROCm) | int8 / int6 all-reduce over the vendor library: 20 MB in 2.53 ms exact, 1.55 ms int8, 1.23 ms int6 | The only implementation in our engine family. Note its warning: error feedback "is not valid ... with norms between the all-reduce and the residual add", which is this model's routed path |
| NVIDIA, fused single-shot all-reduce (TensorRT-LLM), https://developer.nvidia.com/blog/?p=103220 | One-stage all-reduce fused with the following kernel on NVLink; about 27% lower decode latency | Idea already in b12x's one-shot and fused-addend paths |

Quantised payloads only pay where bytes dominate, which is prefill. They are lossy, and for one
user there is nothing left to win (6.1).

## 7. Long-context prefill

What we have **[ours]**: 2,100 tok/s at 120K falling to 900 tok/s at 1M, with 8,192-token chunks
and `expandable_segments:True`.

For scale: four B300 run an 8,192-token chunk in 137 ms, about 60,000 tok/s **[pr]**
(https://github.com/vllm-project/vllm/pull/75326). Hyperflare on four Sparks reports
2,822 tok/s at 13.5K with 4,096-token chunks **[card]** (section 8).

No profile exists of where a chunk's 3.9 s goes. The options below are ordered by how cheap
they are to test.

| Option | Mechanism | Expected gain | Output | Effort | Risk | Switch |
|---|---|---|---|---|---|---|
| Chunk-size sweep | `--max-num-batched-tokens` 2,048 / 4,096 / 8,192 / 16,384. vLLM's GB10 default is 2,048 ([#75682](https://github.com/vllm-project/vllm/pull/75682)); Hyperflare chose 4,096 for this model on GB10; tall GEMMs have a cache cliff on this chip ([#69595](https://github.com/vllm-project/vllm/pull/69595): 2 to 3 times slower past about 12 MiB of activations on two kernel families) | Unknown; a 24 MiB L2 makes it plausible that 8,192 is past a cliff for some layer | None at chunk level, except linear-attention chunk boundaries (rounding) | Hours | None | No |
| Profile one chunk | `nsys --cuda-graph-trace=node` on rank 0 | Tells which rows below matter | | Hours | None | No |
| Large all-reduces off NCCL | 6.3 | +5 to +8% **[estimate]** | Reordering | 1 to 2 days | Medium | No |
| Prefix caching for repeated prefixes | On by default. Hybrid models resume only at a recurrent-state block boundary. `--enable-mamba-shared-prefix-checkpoint` with `--prefix-match-unit` adds a checkpoint where a new prompt leaves a cached one (https://github.com/vllm-project/vllm/blob/main/docs/features/automatic_prefix_caching.md). On SM121 the layer exports no aligned checkpoints itself (that is tied to the cuDNN prefill), so the scheduler splits prefills at block boundaries **[code]** (`gdp_prefill_checkpoint_alignment`) | For a second request over the same 1M-token prefix: 18.5 minutes to seconds. Nothing for a cold prompt | None | Hours to verify hit behaviour with `needle.py` twice | Low. Whether the flags work with this model class is untested | No |
| Keep KV and state across restarts or beyond memory | vLLM offload connectors; hybrid support is still landing ([#71556](https://github.com/vllm-project/vllm/pull/71556), [#72826](https://github.com/vllm-project/vllm/pull/72826)). `--kv-cache-host-pinned` for integrated GPUs merged in October ([#60843](https://github.com/vllm-project/vllm/pull/60843)). Hyperflare has a memory-plus-NVMe prefix store with GB10 measurements ([inference #1243](https://github.com/NVIDIA/hyperflare-inference/pull/1243)); SGLang's branch claims the same ([#59465](https://github.com/sgl-project/sglang/pull/59465)) | Same as above, across restarts | None | Days; not verified for this model in vLLM | Medium | No |
| Linear-attention prefill kernel | FLA Triton today. Candidates: b12x `gdp_prefill` (in our archive; SM121 tuning in fork [#613](https://github.com/local-inference-lab/flashinfer/pull/613)); FlashInfer's experimental Triton backend ([#11030](https://github.com/flashinfer-ai/flashinfer/pull/11030)); fork pull request 21 for the gate kernels | Unknown share. The b12x authors found the 32 layers were "<1% of total TP2 prefill wall time" in their engine once fused ([fork #601](https://github.com/local-inference-lab/flashinfer/pull/601)); on FLA it may be much more | Rounding | Days to a week | Medium | No |
| Sparse attention and indexer at long context | The slowdown from 120K to 1M is in the part that scores every earlier key. Triton on SM121. FlashMLA's kernels are SM100-only ([#75680](https://github.com/vllm-project/vllm/pull/75680)). b12x has a top-2,048 indexer and selected-position attention for SM121 (2.4). HiSparse ([#75369](https://github.com/vllm-project/vllm/pull/75369)) moves KV to host memory and does not make scoring faster | Largest potential at 500K and above; unmeasured | b12x path uses FP8 block-128 KV; different KV format | Weeks: the KV cache layout differs | High | No |
| MXFP8 trunk at prefill row counts | Only with the MXFP8 trunk. b12x is up to 1.89 times slower than cuDNN at 4,096 rows on SM121 ([#10906](https://github.com/flashinfer-ai/flashinfer/issues/10906)); tile-order fix cuts one GEMM from 1,292 to 851 us on GB10 ([#10975](https://github.com/flashinfer-ai/flashinfer/issues/10975)) | Unknown for our shapes | Lossy setting to begin with | Days | Medium | No |
| Sequence-parallel residual | 6.3 | Unknown | Reordering | Weeks | High | No |

## 8. Published numbers for this model

All self-reported unless marked. Settings differ; read as a range.

| Source | Hardware, link | Engine and precision | One user | Several users | Prefill | Notes |
|---|---|---|---|---|---|---|
| **[ours]** | 4 Sparks, ring | vLLM nightly, full precision, 2 drafts | 32.1 | 90.2 (4), 206.8 (16) | 2,100 at 120K | |
| **[ours]** | same | + MXFP8 trunk and linear attention, 3 drafts | 34.5 | 89.8 (4), 203.0 (16) | | |
| Hyperflare package, 12-19 **[card]** https://huggingface.co/rickybrent/NemoChonk-Flash-422B-A24B-Preview-HYPERFLARE-TP4-gb10 | 4 Sparks, **RoCE ring**, two rails | Flare 0.7.7; W4A8 experts; MXFP8 linear-attention projections; MXFP8 draft head; BF16 target head; adaptive drafts up to 7; temperature fixed at 1.0 | 37.8 prose, 42.7 code (512 tokens, end to end) | 107.6 (4) | 2,822 at 13.5K, 4,096-token chunks | Cold boot 117 s; 71.2 GiB per rank; 6 to 7 GiB free; draft acceptance by depth 71 / 47 / 30 / 27 / 15 / 9 / 9%. 1M context and 8 or 16 users "not yet tested" |
| Recipe we started from **[card]** https://huggingface.co/willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM | 4 Sparks, switch | vLLM; MXFP8 trunk and linear attention; RDMA all-reduce; 3 drafts | 39 to 44 | 87 to 88 (4), 179 (16) | | Unchanged since revision `179060d3` |
| https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark **[card]** | 4 Sparks, switch | Fork; MXFP8 trunk and MXFP8 target head; one-shot RDMA | 36.8 stock, 55.3 tuned | 71.5 (4) | | Unchanged since 12-18. Quantises the target head |
| https://github.com/ericlewis/spark-nemochonk **[card]** | 4 and 8 Sparks, switch; now also 2 | vLLM plus own CUDA extension; "lossless" there means NVFP4 trunk and head with unpruned experts | 57.6 (4 Sparks) | 116.9 (4), 199.3 (8) | | 8 Sparks: 39.7 on NCCL against 76.4 with one-shot RDMA; later stages add 3-bit experts and lenient acceptance. Two-Spark stage uses 3-bit experts |
| HF discussion 11 **[card]** https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/discussions/11 | 4 Sparks, switch | Fork, stock, 3 drafts | 24.5 to 25.2 | 62 to 67 (4) | 1,200 to 1,900 at 4K to 8K | No update since 12-18 |
| Upstream model PR **[pr]** https://github.com/vllm-project/vllm/pull/75326 | 4 x B300 | vLLM, W4A8 | 10.1 ms per step verifying 3 drafts | 12.9 ms per step at 16 | 137 ms per 8,192 tokens | For scale: our step is 6 to 8 times longer, our prefill about 28 times slower |
| Flare pack for one GB300 **[card]** https://huggingface.co/local-inference-lab/NemoChonk-Flash-422B-A24B-Preview | 1 x GB300 | Flare, MXFP8 dense | 120 steps/s | 1,871 tok/s (16) | 34,900 to 35,300 | |
| [#75713](https://github.com/vllm-project/vllm/pull/75713) **[pr]** | 8 Sparks, switch | vLLM, TP8 | | +14.4% drafted steps/s at 8 with batch-sharded sampling | | |

Searched, nothing for Flash: the NVIDIA developer forum thread
(https://forums.developer.nvidia.com/t/mistral-5-nano-and-flash-released/392680, Nano only, 24
posts); the model card (no speed figures). HF discussion 15 describes an independent single-GPU
NVFP4 port and gives no Spark numbers. It also says the source ships the attention and
shared-expert linears in MXFP8; our header inventory and the upstream pull request both say
BF16 for Flash, so that sentence describes Nano.

## 9. Other engines: does it load this model today?

| Engine | Loads Flash today? | Multi-node on Sparks? | Reported speed for Flash | Source |
|---|---|---|---|---|
| **Hyperflare / Flare** (NVIDIA, Rust, Apache-2.0; recipes by Local Inference Lab) | Yes. Recipe `mistral5`, Flash variant; kernels from the same b12x fork we vendor | Yes, with `--roce-ring`. The recipe docs: "TP4 export and serving, cross-node RoCE TP, and SM103/SM121 execution are declared but unqualified" | Section 8 | https://github.com/NVIDIA/hyperflare-inference (v0.7.7, 12-18); https://github.com/local-inference-lab/hyperflare-recipes/blob/main/docs/models/mistral.md |
| SGLang | Not in `main`. A day-0 branch and image exist; the merge is split into four open pull requests. One more adds Flash on Hopper. It routes MXFP8 linears to b12x on SM12x; nothing else for SM121 | Not stated | None for Sparks | https://github.com/sgl-project/sglang/pull/59465, [#59476](https://github.com/sgl-project/sglang/pull/59476), [#59565](https://github.com/sgl-project/sglang/pull/59565), [#59290](https://github.com/sgl-project/sglang/pull/59290) |
| TensorRT-LLM | No. The clamped activation for its MoE kernel is an open pull request from 12-19 | n/a | None | https://github.com/NVIDIA/TensorRT-LLM/pull/24332 |
| llama.cpp | Yes, merged 12-17, built-in MTP 12-18. Tensor split mode for this architecture is an open pull request, tested on Nano with two Intel cards, where it halved decode speed (59.1 to 31.9 tok/s) | Only its RPC mode; no report | None on Sparks | https://github.com/ggml-org/llama.cpp/pull/35028, [#35052](https://github.com/ggml-org/llama.cpp/pull/35052), [#35165](https://github.com/ggml-org/llama.cpp/pull/35165) |
| ExLlamaV3 | Architecture support is "in `dev` now" (12-19). Community EXL3 packs of Flash at 1.9 and 3.0 bits per weight are listed on Hugging Face (cards not read) | No multi-node | None | https://github.com/turboderp-org/exllamav3/issues/789; https://huggingface.co/tekosML/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw |
| Mistral's fork | Datacenter Blackwell and Hopper only; unchanged | No | | 2.2 |

Hyperflare is the one that matters. It is the b12x authors' own engine, so it shows what those
kernels give when everything is wired: roughly +15 to +30% over our best full-precision vLLM
result for one user and +20% for four, with a different draft policy and at temperature 1.0,
so the comparison is loose. Costs seen on its card: 71 GiB per rank and 6 to 7 GiB free per
Spark, against our 29 to 32 GiB free; fixed sampling temperature; a 259 GiB prepared package
from a third-party publisher, or a long export of our own.

## 10. Where this note contradicts the brief

1. **"A W4A8 kernel ... not adopted" as lossy against a W4A16 reference.** W4A8 is what the
   reference engine runs on datacenter Blackwell. Section 4.
2. **"No published recipe covers a ring"** (our README and survey). One does since 12-19, on
   another engine. Section 8.
3. **"The BF16 trunk is ... about 79% of the weight bytes read per decoded token."** True for
   one position. Per step with draft tokens the experts are about 27% at two drafts and 33%
   at three, replicated layers add 12%, and at sixteen users experts dominate. Section 5.6.
   Estimate, not a measurement.
4. **"Over 1 MiB it goes to NCCL."** That is a setting in patch 0011, not a limit of the
   library. Section 6.3.
5. **"The third draft token costs 9.6 ms and we do not know why."** By the byte count the
   third looks normal and the second looks cheap. Section 5.6. Unverified.
6. **The MXFP8 trunk's measured loss** applies to up to eight rows only. Section 5.4.

## 11. Not verified

- Anything on the Sparks. No option in this note has been run by us.
- Every gain marked **[estimate]**, and the byte budget in section 5, which assumes each
  distinct expert is read once per step and routing is uniform.
- The count of 128 all-reduces per step (read from source, not counted on the device).
- That Humming accepts `{"moe":{"activation":"mxfp8"}}` for this activation on SM121.
- That b12x's MXFP8 activation rounding equals FlashInfer's CuTe-DSL kernel's.
- That the wrong-value bug of FlashInfer 0.7.7's MXFP8 A16 path occurs on SM121.
- That BF12 packing covers Flash's trunk weights as well as it covers Nano's head (exponent
  statistics were published for two Nano tensors only).
- That batch-sharded sampling gives identical tokens for this model, and that its exchange
  stays on neighbour links on a ring.
- That `--enable-mamba-shared-prefix-checkpoint` and the offload connectors work with this
  model class.
- All third-party speeds in section 8. None has independent confirmation. The Hyperflare ring
  package comes from a single community publisher and was not downloaded or run.
- Fork pull requests 614, 609, 615, 599 and 558 were listed from their titles, not read.
- The "Towards Low-bit Communication" paper and the NVIDIA single-shot all-reduce post are
  cited from search summaries; the other three papers from their abstract pages only.
- That the RDMA helper really parks on the direct transport on our Sparks (read in source,
  not observed).
- Reddit was not searched (the search client is refused).
- Whether Hyperflare's licence terms, package signing and export time suit us was not looked at.

## 12. Ranking, from this half only

### One-user decode speed

1. **A small-batch BF16 kernel for the trunk** (5.1): SM121 skinny-GEMM plans for Flash's
   shapes, or b12x `bf16_gemv`. +5 to +12% estimated, full precision, days.
2. **Lossless 12-bit BF16 packing** (5.2). +8 to +18% estimated if it covers the trunk,
   weights bit-exact, one to two weeks, new code. Do 1 first; it shows how much of the step
   really is BF16 reads.
3. **Measure Hyperflare on the ring** (section 9). Not a patch but the fastest way to learn
   the ceiling of the kernel route: reported 38 to 43 tok/s. Days, mostly export and
   qualification. Also the only path to b12x's linear-attention and sparse-attention kernels
   without porting them.
4. **Fused linear-attention decode** (section 3): fork pull request 15, with the preparation
   gate widened. +2 to +5%, one to two days, low risk.
5. **Settle the expert activation question** (4 and 5.3): Humming W4A8 by flag, then b12x at
   the fork's head. Hours. Gain uncertain, but it decides whether a whole family of faster
   expert kernels is admissible.

Not ranked: more communication work for one user (2 to 3 ms left), and the head (6% of bytes).

### Sixteen-user throughput

1. **Batch-sharded sampling** (6.3): six lines and a flag. +3 to +8% estimated.
2. **The expert kernel** (5.3 and 4): at sixteen users the step is expert reads, so this is
   the kernel that sets throughput. Retest b12x at the fork's head at 16 and 32 users;
   admissible once section 4's test is done.
3. **Large messages off NCCL** (6.3): at 48 rows the reductions are 540 KB each. A few percent.

Outside our half but implied by 5.6: fewer verified rows per accepted token, and more than
sixteen requests per step.

### Long-context prefill

1. **Profile one chunk, and sweep the chunk size** (section 7). Hours, no code. Everything
   else in prefill is a guess until this exists.
2. **Prefix caching verified for this model**, with the shared-prefix checkpoint. Does nothing
   for a cold prompt and removes the 18.5 minutes for a repeated one.
3. **Large all-reduces through b12x's ring kernels** (6.3). +5 to +8% estimated.

The big prefill items (sparse-attention and indexer kernels for SM121, linear-attention
prefill, a sequence-parallel residual) are weeks each in vLLM and already exist in Hyperflare.
That is a second reason to measure it before porting.
