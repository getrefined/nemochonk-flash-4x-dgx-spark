# Notes on the starting recipe

Recipe: `willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM` on Hugging Face, revision
`179060d3dbe28032af14eac8157d3b3577b40f91`, Apache-2.0. Read 2026-12-18; not yet run by us.

## What it builds

- Base: an official `vllm/vllm-openai` nightly image pinned by digest
  (`sha256:1e677792c92d...`).
- 13 patches applied to the installed vLLM, Python only:
  - `0001` is upstream pull request 75326 (the model itself), 448 KB.
  - `0002` lets sparse attention accept SM12x.
  - `0004`, `0005` are upstream pull requests 75384 (b12x MXFP8 linears) and 75378 (quantised
    draft head).
  - `0006` adds the clamped squared ReLU to the b12x expert kernel.
  - `0007` keeps the NVLink-only fused all-reduce off on SM12x.
  - `0008`, `0010`, `0013` convert the BF16 trunk and GDP projections to MXFP8 at load, on the
    CPU.
  - `0009` enables the small BF16 GEMM kernel on SM12x.
  - `0011` adds a direct RDMA all-reduce for small messages.
  - `0012`, `0014` are parser fixes.
- **It also downloads code at build time** from a third-party FlashInfer fork,
  `local-inference-lab/flashinfer` at commit `cb71676c`, and replaces the image's `b12x`
  package with it. That code is not in the recipe repo and has not been read by us yet.

## What matters for a ring

- The start script gives each Spark one fabric device, one address and one GID index, and
  starts vLLM with `--nnodes 4 --node-rank R --distributed-executor-backend mp`.
- Its NCCL settings (`NCCL_IB_MERGE_NICS=0`, `NCCL_CROSS_NIC=0`, no `NCCL_ALGO`) let NCCL
  connect any pair of ranks. On a ring the opposite Spark has no link.
- Its RDMA all-reduce "RDMA-writes [the message] to every peer". On a ring one of the three
  peers is unreachable, so `VLLM_ALLREDUCE_B12X_ROCE` must stay `0` until there is a
  ring-capable replacement.
- So on the ring we keep its image and patches, turn its RDMA all-reduce off, and replace its
  NCCL settings with a ring profile: ranks in cable order, `NCCL_ALGO=Ring`, per-neighbour
  devices, and the NCCL build with the ring and AArch64 fixes from spark-ds41f.
- The control plane (process-group setup over TCP) can use the ordinary LAN, which reaches
  every Spark.

## Its lossy and lossless switches

- `VLLM_ML5_TRUNK=mxfp8`, `VLLM_ML5_GDP=mxfp8` and `draft_lm_head_quantization: nvfp4` are the
  speed changes. The first two change the model's numerics; the draft head does not change
  what is accepted, only how often drafts are right.
- With all three off it is the reference path. Our first boot should use that.

## Other things it does that we should keep

- A memory guard that stops the engine below 10 GiB available, because a Spark that runs out
  of memory stops answering ssh.
- `cool.sh`: moves busy-waiting helper threads to the efficient cores.
- Caches for compiled kernels on local disk, so later starts are faster.
