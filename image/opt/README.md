# vLLM optimisation patches

Not part of the serving image. `image/Dockerfile.opt` applies a chosen set on top of it as a
separate tag (`deploy/build-opt.sh`), so each can be measured against the reference path and
left out. 0201 to 0204 are our ports from another project (see their rows). Of the rest, all but 0101 to 0109 come unchanged from `willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM` on Hugging
Face (revision `179060d3`, Apache-2.0), which keeps the numbering.

| Patch | What it does | Switch | Changes the numbers? |
|---|---|---|---|
| 0004 | vLLM pull request 75384: prefer the b12x kernel for MXFP8 linears on SM12x | none (only matters once a layer is MXFP8) | no |
| 0005 | vLLM pull request 75378: the drafter may use a quantised copy of the output layer | `MTP_HEAD=nvfp4` | drafts only; accepted tokens are still checked by the full model |
| 0006 | b12x expert kernel with the model's clamped ReLU² activation. Needs the vendored b12x (`B12X=cb71676c`, see `image/flashinfer`). It runs the experts with MXFP8 activations (W4A8) | `--moe-backend b12x` | yes; measured, no gain for one user, runs do not repeat; not adopted |
| 0008 | Convert the BF16 trunk to MXFP8 while loading | `VLLM_ML5_TRUNK=mxfp8` | yes, lossy |
| 0009 | Small-batch BF16 GEMM kernel on SM12x for the router and decay projections | none | to be measured |
| 0010 | Convert the linear-attention projections to MXFP8 as well (needs 0008) | `VLLM_ML5_GDP=mxfp8` | yes, lossy |
| 0013 | Do the MXFP8 conversion on the CPU where CPU and GPU share memory (needs 0010) | none | no |
| 0011 | Small tensor-parallel all-reduces go through b12x's RDMA all-reduce instead of NCCL. Needs the vendored b12x (`B12X=cb71676c`). As published it writes to every peer, so on a ring it also needs 0103 | `VLLM_ALLREDUCE_B12X_ROCE=1` | to be measured |
| 0101 | Ours: batch-invariant mode pins the all-reduce to a tree, which a ring has no link for; this lets it keep the ring | `VLLM_BATCH_INVARIANT=1` with `VLLM_BATCH_INVARIANT_NCCL_ALGO=ring` | makes runs repeatable; a measuring mode, slower |
| 0102 | Ours: turns off the Humming expert kernel's stream-K path on its own, which is where two runs of one prompt differ | `VLLM_HUMMING_BATCH_INVARIANT=1` | makes runs repeatable, at no measured speed cost |
| 0103 | Ours: passes b12x's neighbour-ring mode to 0011, so each rank connects only its two neighbours (needs 0011) | `VLLM_ALLREDUCE_B12X_ROCE_RING=1` | to be measured |
| 0104 | Pull request 15 of `mistral/Mistral5-NemoChonk-Preview`, without its test file: decode and speculative-verify windows that Cake does not take (all of them on SM121) run in one fused Triton kernel instead of the gates plus FLA's recurrent kernel. Tile sweep without a rebuild: `VLLM_ML5_GDP_FUSED_DECODE_BV=8\|16\|32\|64` forces the tile, `VLLM_ML5_GDP_FUSED_DECODE_SM_COUNT` changes the SM count its choice uses | `VLLM_ML5_GDP_FUSED_DECODE=1` | in decode only (gates computed in the kernel); decode accuracy not yet measured. Speed: +4% for one and four users, +0.6% at sixteen |
| 0105 | vLLM pull request 75713: `compute_logits_local` for this model, so each rank samples its own requests instead of gathering full-vocabulary logits | `--enable-batch-sharded-sampling` (in `EXTRA_ARGS`) | upstream's test expects the same output. **Does not start on a ring**: its all-to-all needs a path between every pair of ranks. Retest on a switch |
| 0106 | Ours: convert the two latent projections around the routed experts to MXFP8 as well (needs 0008 and 0013). Mistral ships them in BF16 in both models; they are replicated, so every rank reads them whole on every step, and after 0008 and 0010 they are the largest BF16 read left | `VLLM_ML5_LATENT=mxfp8` for both, or `VLLM_ML5_LATENT_DOWN=mxfp8` / `VLLM_ML5_LATENT_UP=mxfp8` for one | yes, lossy; to be measured |
| 0107 | Ours: split the latent up-projection across the ranks by its input (needs 0106). Each rank reads a quarter of the weight and adds its partial result to the shared experts' partial result before that all-reduce, so no collective is added. The down-projection cannot be split this way: the routed experts need the whole latent on every rank. Not for the sequence-parallel residual path | `VLLM_ML5_LATENT_UP_SHARD=1` | same weights, different summation order. Speed: +3.6% for one user, about +2% at four, +1% at sixteen; prefill unchanged |
| 0108 | Ours: vLLM's NVFP4 and MXFP4 b12x linear kernels look for b12x's scale-swizzle helper in `_lib.intrinsics`; the vendored b12x keeps it in `_lib.intrinsics.reference`. Look in both. Needed to start any 4-bit dense linear on the vendored b12x | none | no |
| 0109 | Ours, on the vendored b12x: its packed-linear entry point reads `plan.query`, which the multi-size plan from `plan_regimes` does not have. Read it only when present. Needed with 0108 for 4-bit dense linears (`--quantization-config '{"linear": "nvfp4"}'` with `--kernel-config '{"linear_backend_per_quant": {"nvfp4_w4a16": "b12x"}}'`) | none | no |
| 0201 | Ported from `ericlewis/spark-nemochonk` (commit `88c798d`, Apache-2.0), its patch 0012 in part: the experts' clamped ReLU² runs as one Triton kernel instead of Humming's input processing. Our port divides the way Humming does, so results should match | `VLLM_ML5_FAST_MOE_ACT=1` | not expected to; to be measured |
| 0202 | Same source, patch 0017 in part: plain chat (no tools, no response format) decodes without the grammar | `VLLM_ML5_SKIP_PLAIN_CHAT_GRAMMAR=1` | yes: unconstrained plain chat |
| 0203 | Same source, patch 0007 in part: small-batch BF16 kernels for the two indexer projections and a CUDA kernel for the wide-residual read. **Not buildable yet**: it needs the source's CUDA extension compiled into the image, and `Dockerfile.opt` has no compile step. Built with fast-math, so not bit-exact; its split-K path uses atomic adds, so runs may not repeat | `VLLM_ML5_SM121_BF16_GEMV=1`, `VLLM_ML5_SM121_WIDERES=1` | yes, slightly |
| 0204 | Same source, patch 0018 in part: compiles the sparse-attention split kernel at start-up instead of during the first long prompt | `VLLM_ML5_SPARSE_MQA_WARMUP=1` | no |

Build with the vendored b12x: `B12X=cb71676c deploy/build-opt.sh "<patches>" <tag>`.
