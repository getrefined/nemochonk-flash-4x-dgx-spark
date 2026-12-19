# vLLM optimisation patches

Not part of the serving image. `image/Dockerfile.opt` applies a chosen set on top of it as a
separate tag (`deploy/build-opt.sh`), so each can be measured against the reference path and
left out. All but 0101, 0102 and 0103 come unchanged from `willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM` on Hugging
Face (revision `179060d3`, Apache-2.0), which keeps the numbering.

| Patch | What it does | Switch | Changes the numbers? |
|---|---|---|---|
| 0004 | vLLM pull request 75384: prefer the b12x kernel for MXFP8 linears on SM12x | none (only matters once a layer is MXFP8) | no |
| 0005 | vLLM pull request 75378: the drafter may use a quantised copy of the output layer | `MTP_HEAD=nvfp4` | drafts only; accepted tokens are still checked by the full model |
| 0006 | b12x expert kernel with the model's clamped ReLU² activation. Cannot run on this image: it passes `relu2_clamp_scale`, which the b12x in stock FlashInfer 0.7.7 does not have (checked 2026-12-19), so it needs the vendored b12x (`B12X=cb71676c`, see `image/flashinfer`) | `--moe-backend` | not measured |
| 0008 | Convert the BF16 trunk to MXFP8 while loading | `VLLM_ML5_TRUNK=mxfp8` | yes, lossy |
| 0009 | Small-batch BF16 GEMM kernel on SM12x for the router and decay projections | none | to be measured |
| 0010 | Convert the linear-attention projections to MXFP8 as well (needs 0008) | `VLLM_ML5_GDP=mxfp8` | yes, lossy |
| 0013 | Do the MXFP8 conversion on the CPU where CPU and GPU share memory (needs 0010) | none | no |
| 0011 | Small tensor-parallel all-reduces go through b12x's RDMA all-reduce instead of NCCL. Needs the vendored b12x (`B12X=cb71676c`). As published it writes to every peer, so on a ring it also needs 0103 | `VLLM_ALLREDUCE_B12X_ROCE=1` | to be measured |
| 0101 | Ours: batch-invariant mode pins the all-reduce to a tree, which a ring has no link for; this lets it keep the ring | `VLLM_BATCH_INVARIANT=1` with `VLLM_BATCH_INVARIANT_NCCL_ALGO=ring` | makes runs repeatable; a measuring mode, slower |
| 0102 | Ours: turns off the Humming expert kernel's stream-K path on its own, which is where two runs of one prompt differ | `VLLM_HUMMING_BATCH_INVARIANT=1` | makes runs repeatable, at no measured speed cost |
| 0103 | Ours: passes b12x's neighbour-ring mode to 0011, so each rank connects only its two neighbours (needs 0011) | `VLLM_ALLREDUCE_B12X_ROCE_RING=1` | to be measured |

Build with the vendored b12x: `B12X=cb71676c deploy/build-opt.sh "<patches>" <tag>`.
