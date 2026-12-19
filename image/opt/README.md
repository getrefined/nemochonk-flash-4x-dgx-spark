# vLLM optimisation patches

Not part of the serving image. `image/Dockerfile.opt` applies a chosen set on top of it as a
separate tag (`deploy/build-opt.sh`), so each can be measured against the reference path and
left out. All but 0101 come unchanged from `willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM` on Hugging
Face (revision `179060d3`, Apache-2.0), which keeps the numbering.

| Patch | What it does | Switch | Changes the numbers? |
|---|---|---|---|
| 0004 | vLLM pull request 75384: prefer the b12x kernel for MXFP8 linears on SM12x | none (only matters once a layer is MXFP8) | no |
| 0005 | vLLM pull request 75378: the drafter may use a quantised copy of the output layer | `MTP_HEAD=nvfp4` | drafts only; accepted tokens are still checked by the full model |
| 0006 | b12x expert kernel with the model's clamped ReLU² activation | `--moe-backend` | to be measured |
| 0008 | Convert the BF16 trunk to MXFP8 while loading | `VLLM_ML5_TRUNK=mxfp8` | yes, lossy |
| 0009 | Small-batch BF16 GEMM kernel on SM12x for the router and decay projections | none | to be measured |
| 0010 | Convert the linear-attention projections to MXFP8 as well (needs 0008) | `VLLM_ML5_GDP=mxfp8` | yes, lossy |
| 0013 | Do the MXFP8 conversion on the CPU where CPU and GPU share memory (needs 0010) | none | no |
| 0101 | Ours: batch-invariant mode pins the all-reduce to a tree, which a ring has no link for; this lets it keep the ring | `VLLM_BATCH_INVARIANT=1` with `VLLM_BATCH_INVARIANT_NCCL_ALGO=ring` | makes runs repeatable; a measuring mode, slower |

The direct RDMA all-reduce (the recipe's 0011) is not here: it writes to every peer, which a
ring cannot do.
