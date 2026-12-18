# Running Mistral 5 Flash on four DGX Sparks: engine survey

Date: 2026-12-18. Model: `mistralai/NemoChonk-Flash-422B-A24B-Preview` at revision
`5941d164b2d55751022d52304750b9878eafac29` (released 2026-12-17).

Every claim below is marked with where it comes from:

- **[code]** read in source, with the file named;
- **[data]** computed from the checkpoint's safetensors headers (`tools/tensor_inventory.py`,
  output in `data/flash-tensor-groups.txt`);
- **[api]** returned by a registry API on 2026-12-18;
- **[estimate]** arithmetic on the above, not measured;
- **[untested]** expected from the code, not yet run on a Spark.

Nothing in this document has been run on a GPU yet.

> **Read section 7 first.** A sweep of issues, pull requests and model-hub posts, finished after
> sections 1 to 6 were written, found that other people already run this model on four Sparks.
> Their reports agree with the analysis below and change the plan from "port it" to "adopt a
> recipe and adapt it to a ring".

## 1. The target

Four DGX Sparks. Each has one GB10 chip (CUDA compute capability 12.1, "SM121"), 128 GB of
memory shared between CPU and GPU (about 121 GiB usable), aarch64, kernel 7.0.0-1019-nvidia
with 4 KiB pages, driver 580.178.04, and two ConnectX-7 200G ports. The four are cabled in a
ring with no switch, so each Spark has a direct RoCE link to two neighbours and none to the
Spark opposite.

## 2. What the model is

Sources: `data/flash-params.json` (the checkpoint's `params.json`) and
`data/flash-tensor-groups.txt`.

- 92 sublayers on a 5,632-wide, three-stream "wide residual": 52 mixers and 40 feed-forward
  blocks. **[data]**
  - 40 mixers are GDP linear attention (a gated delta rule with three Householder updates and a
    recurrent state per sequence).
  - 12 mixers are DSA sparse attention: an indexer picks the top 2,048 earlier tokens, and
    attention runs over only those, with one KV head.
  - 36 feed-forward blocks are a latent mixture of experts: project 5,632 down to 1,536, route
    to 10 of 512 experts (1,536 to 7,168 to 1,536, tanh-clamped squared ReLU), project back up,
    plus one shared expert at full width.
  - 4 feed-forward blocks are plain dense (5,632 to 22,528 to 5,632).
- A 3-token MTP drafter (one extra MoE layer) ships inside the checkpoint.
- A Pixtral vision encoder (30 layers, 2,048 wide) ships inside the checkpoint.
- Tokenizer: Mistral `tekken.json` v15, 262,144 entries.

### Where the bytes are **[data]**

| Part | Stored as | Size |
| --- | --- | --- |
| Routed experts, 36 layers x 512 | MXFP4 (4-bit codes, one 8-bit scale per 32 values) | 200.8 GiB |
| Trunk: attention, shared experts, dense FFNs, projections | BF16 | 25.0 GiB |
| Input embedding and output head | BF16 | 2.75 GiB each |
| MTP drafter | MXFP4 experts, BF16 rest | 6.1 GiB |
| Vision encoder and adapter | BF16 | 3.2 GiB |
| **Total** | | **240.5 GiB** |

Split four ways by tensor parallelism that is about 60 GiB per Spark, which leaves roughly
55 GiB per Spark for the KV cache, recurrent states, activations and the OS. Memory is not the
constraint. This is unlike DeepSeek V4.1 Flash, which only fits four Sparks with large-page
kernels and tight budgets.

### What one decode step reads **[data] [estimate]**

A Spark's decode speed at low concurrency is set by how many bytes of weights each step pulls
through memory. Per generated position:

| Read every step | Size |
| --- | --- |
| Whole BF16 trunk | 24.97 GiB |
| Output head | 2.75 GiB |
| 10 of 512 routed experts in each of 36 layers | 3.92 GiB |
| **Total** | **31.65 GiB** |

**The 4-bit experts are 83% of the file but only 12% of the traffic. The BF16 trunk is 10% of
the file and 79% of the traffic.** That reverses the usual intuition and drives the plan:

| Trunk and head precision | Read per step | Relative step cost |
| --- | --- | --- |
| BF16, as shipped | 31.65 GiB | 1.00 |
| 8-bit (MXFP8) | 17.78 GiB | 0.56 |
| 4-bit | 10.85 GiB | 0.34 |

Rough ceiling for one user, assuming all four Sparks read in parallel at 150 to 230 GB/s each:
18 to 27 steps a second on the BF16 trunk, 32 to 48 with an 8-bit trunk. A step yields one
token, or up to four with MTP when the drafts are accepted; each MTP draft re-reads the
2.75 GiB head, so MTP only pays above a modest acceptance rate. Real numbers will be lower
until per-layer overheads are tuned. Under concurrency the same reads are shared by the whole
batch, so total throughput scales well past the one-user figure.

> **Corrections after review (2026-12-18).**
> - The 8-bit and 4-bit rows above also quantise the output head. Reports on the fork (issue
>   #20) say quantising the target head triples the NLL delta and breaks tool-call JSON, so the
>   head should stay BF16. With an 8-bit trunk and a BF16 head a step reads 19.16 GiB (0.61).
> - The ceiling is per step and for one position. Published stock figures of 24 to 37 tok/s
>   were measured with 3-token MTP at about 2.9 tokens accepted per step, which is only 8 to 13
>   steps a second: **two to three times below this ceiling, not a match for it.** The gap is
>   MTP's extra positions (each routes to its own experts), the drafter's own reads, and
>   all-reduce latency. Profile before assuming the trunk is the first thing to fix.

Mistral trained the model at MXFP8 precision (model card, "Model Provenance"), and the Nano
sibling ships with an MXFP8 trunk, so an 8-bit trunk is likely close to lossless. That needs
measuring, not assuming.

## 3. The reference engine: Mistral's vLLM fork

`github.com/mistral/Mistral5-NemoChonk-Preview`, one commit (`16916ca8`, 2026-12-17), Apache-2.0.

### It is a thin layer over upstream vLLM **[code]**

Compared file by file with upstream `vllm-project/vllm` at `5443de9e` (2026-12-14), the commit
the fork names as its precompiled-wheel base:

- one new package, `vllm/models/mistral/mistral_large5/` (about 9,500 lines), plus
  `vllm/models/mistral/common/layer_pattern.py`;
- 34 changed files, all Python except `cmake/external_projects/flashmla.cmake`;
- no changes under `csrc/`.

So the model code can be laid over a stock vLLM build of that commit with no compilation. The
only compiled piece the fork adds is the SM100 sparse-attention kernel, which a GB10 cannot use
anyway.

An official ARM64 image of exactly that commit exists **[api]**:
`vllm/vllm-openai:cu135-nightly-5443de9e975463966b139b7d0432f074b3f0cfc2` (11.6 GB, arm64).

All kernel libraries the fork imports publish aarch64 or pure-Python wheels **[api]**:
`humming-kernels`, `flashinfer-python` (which carries `b12x`), `fla-core`,
`nvidia-cudnn-frontend`, `runai-model-streamer`.

### What it does on a GB10 **[code]**

The fork names SM100/SM103 (datacenter Blackwell) and SM90 (Hopper). A GB10 is neither. Path by
path:

| Component | SM100 path | SM90 path | On SM121 as written |
| --- | --- | --- | --- |
| Routed experts (MXFP4 weights, MXFP8 activations) | FlashInfer CuTe-DSL W4A8 | Humming | **Fails.** `mxfp4_routed_experts.py` sends every non-SM90 device to the CuTe-DSL class, whose `_supports_current_device` accepts only 10.0 and 10.3 |
| GDP prefill | cuDNN Frost (SM100/103/107 only) | FLA Triton kernels | Falls back to FLA |
| GDP decode | FlashInfer "Cake" if supported | FLA recurrent kernel | Cake if `is_cake_gdp_supported` says yes, else FLA |
| Sparse attention | FlashMLA SM100 (source build) | Triton | Falls back to Triton |
| Wide residual read/write, MXFP8 quantisation | Triton | Triton | Same Triton kernels |
| Fused all-reduce + residual | NVLink multicast only | off | Off |
| Sequence-parallel residual | SM100 only | off | Off |
| Small BF16 GEMMs (`ll_bf16_gemm`) | CuTe-DSL | CuTe-DSL | Falls back to plain `F.linear` |

**One hard blocker, and it is a routing decision, not a missing kernel.** Humming, the SM90
expert backend, already has an SM120+ branch: `humming/schema.py` enables MXFP8 activations with
MX-scaled weights when `sm_version >= 120`, and its device check is "capability 7.5 or newer".
Humming also implements the model's clamped squared-ReLU activation (the fork added it), but
only when `moe_backend == "humming"`, which the fork sets only on SM90. Sending SM12x down the
SM90 branch is a change of a few lines in `moe.py` and `mxfp4_routed_experts.py`. **[untested]**

Correction after review: people who ran this on SM120 and SM121 report Humming choosing 4-bit
weights with **BF16 activations** (`w=float4e2m1, a=none`), not MXFP8 activations. The
`sm_version >= 120` branch read above is not what gets selected for these experts in practice.

### Upstream already has SM12x-native kernels the fork does not use **[code]**

Upstream vLLM ships a `b12x` kernel family (in FlashInfer) written for SM120/SM121, "RTX Pro
6000 / DGX Spark" in its own docstring:

- `B12xExperts` (`fused_moe/b12x.py`): fused MoE for MXFP4 weights with MXFP8 or BF16
  activations. Activations supported: SiLU, SiTU, SwiGLU, plain squared ReLU. **Not** the
  tanh-clamped squared ReLU this model needs.
- `B12xMxfp8LinearKernel`, `B12xMxFp4LinearKernel`, an FP8 linear: native block-scaled dense
  GEMMs on SM120.
- A b12x paged-attention backend.

These are the route to speed later: an 8-bit trunk on `B12xMxfp8LinearKernel`, and the experts
on `B12xExperts` once the clamp is added to its activation.

### Multi-node **[code]**

vLLM's multiprocessing executor takes `--nnodes` and `--node-rank` (`vllm/config/parallel.py`),
so four hosts can form one tensor-parallel group without Ray. Collectives across hosts go
through NCCL. The fork's own cross-GPU optimisations (fused all-reduce, sequence-parallel
residual) are NVLink or SM100 only and stay off.

The fork's README lists tensor parallelism as the only validated mode. The model class does
implement `SupportsPP` (pipeline parallelism), unvalidated.

## 4. Prior art for vLLM on a four-Spark ring: spark-ds41f

`github.com/christopherowen/spark-ds41f` (Apache-2.0) serves DeepSeek V4.1 Flash on one to eight
Sparks. Its DeepSeek kernels do not transfer, but three model-agnostic pieces do:

1. **A vLLM base one commit-day away from the fork's.** It pins upstream `f07ca063` (captured
   2026-12-14) with the same CUDA 13.5 ARM64 nightly image family. **[code: `upstreams.lock.json`]**
2. **NCCL rebuilt for SM121 with four patches** (`patches/nccl/`):
   - `0001` fixes a real hang on AArch64 in NCCL's RoCE send path (NVIDIA/nccl#1983; a missing
     load fence lets two reads reorder and the proxy thread spins forever).
   - `0002` to `0004` balance ring channels across both directions and both NIC roots.
   - With `NCCL_ALGO=Ring` and ranks numbered in cable order, every collective stays on
     neighbour links, so the ring needs no switch and no relaying.
     **[code: `docs/switchless-topology.md`]**
3. **sparknet** (`christopherowen/dgx-spark-networking`, Apache-2.0): one-shot RoCE collectives
   for the many small all-reduces of decode, hooked in at vLLM's `CudaCommunicator`. Their
   patch `0038` gates it on a DeepSeek setting, so it needs a small re-gate to serve another
   model.

It also documents what we do not need: its 64 KiB kernel and DKMS memory saver exist to make
DeepSeek's 552B fit. Mistral 5 Flash at 60 GiB per Spark should run on the stock kernel.

## 5. Routes considered

| Route | Verdict |
| --- | --- |
| **A. Mistral's fork, patched for SM121, tensor-parallel over an NCCL ring** | **Recommended start.** Smallest change, reference numerics, every feature (vision, tools, reasoning, MTP, 1M context) |
| B. A (as base), then replace hot paths with SM12x kernels and an 8-bit trunk | **Recommended follow-on.** Where the speed is; each step is measurable against A |
| C. Our own engine from scratch, pico style | Not now. GDP, sparse attention with an indexer, wide residual, latent MoE, MTP and vision are months of work before the first token. Revisit only if profiling of B shows the vLLM frame itself is the limit |
| D. Pipeline parallelism (a quarter of the layers per Spark) | No for interactive use: no all-reduces, but one user's token crosses all four Sparks in series, about four times slower. Possible later for batch throughput; unvalidated upstream |
| E. llama.cpp / GGUF | No. Support merged on 2026-12-17 (ggml-org/llama.cpp#35028), so this row's first reason was wrong when written; the remaining reason stands: its multi-host mode is slow, and 241 GiB does not fit one Spark |
| F. EXL3 / TensorFold | No. Needs an architecture port and a re-quantisation of 422B parameters that are already 4-bit where it matters |
| G. Three Sparks | No. Head counts (40, 32, 8) do not divide by 3 |

## 6. Risks and unknowns, in the order they will be met

1. **Humming on SM121** for this exact shape (512 experts, MXFP4 x MXFP8, clamped ReLU², TP
   shards of 1,792). Expected from the code; unproven. Fallback: Humming with BF16 activations.
2. **FLA GDP prefill speed** on a GB10. The fast path (cuDNN Frost) is SM100-only. Long prompts
   may be slow until this has its own kernel.
3. **Per-step overhead.** Roughly 90 to 130 small all-reduces per step: at least one per mixer
   and per feed-forward block (92), more if the MoE's routed and shared paths reduce separately
   **[estimate, to be counted on device]**. At around 100 microseconds each over stock NCCL
   that is 9 to 13 ms a step. sparknet exists for this.
4. **Loading.** Each rank reads all 241 GiB and keeps a quarter. On a Spark the page cache and
   the GPU share memory, so reads must bypass the cache (O_DIRECT) or loading will squeeze the
   model.
5. **8-bit trunk quality.** Needs a like-for-like comparison with the BF16 trunk before use.
6. **Licence.** Mistral 5 Ecosystem Open-Weight License: fine for internal use; a hosted service
   for third parties, or a licensee above $1B revenue, needs an agreement with Mistral.

## 7. Community state (sweep finished 2026-12-18, after sections 1 to 6)

Full list with a URL per claim: `2026-12-18-community-sweep.md`. Every number is self-reported
by its author. Three claims were re-checked directly: upstream PR #75326 is merged, and the two
recipe repos below exist with the files described.

- **Upstream vLLM merged the model on 2026-12-18** (vllm-project/vllm#75326). Upstream `main`
  needs one line changed for SM12x (the sparse-attention capability check) and
  `--moe-backend humming`.
- **At least four people report Flash on four Sparks at tensor-parallel 4.** Stock speed for
  one user is 24 to 37 tok/s with MTP on, which is two to three times below the per-step
  ceiling in section 2 (see the correction there). Tuned recipes
  report 43 to 57 tok/s, from exactly the two levers named above: an 8-bit trunk converted at
  load, and a one-shot RDMA all-reduce in place of NCCL for small messages.
- **Two published recipes, both Apache-2.0:**
  - `willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM` (Hugging Face): upstream vLLM nightly
    plus 13 Python-only patches. 43 to 44 tok/s for one user, 179 tok/s total at 16. GSM8K on
    all 1,319 questions: 97.42% against 97.65% at Mistral's precision.
  - `tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark` (GitHub): Mistral's fork plus changes.
    55 tok/s for one user; accuracy checked on 50 questions only.
- **Both assume a switch**: one fabric port and one address per Spark, every Spark reaching
  every other. Our Sparks are a ring with no switch. No published recipe covers a ring.
- **Corrections to sections 3 and 6:**
  - The fused all-reduce does not stay off by itself on SM121. Its gate passes and it then
    crashes at start-up; set `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0`.
  - Memory is tighter than section 2 suggests: 61 to 64 GiB of weights per Spark and, in one
    report, only 8 to 10 GiB free at 1M context. Another reports 26 to 30 GB free with a
    16 GiB KV cache.
  - `--dtype bfloat16` must be given, or the dtype is inferred as float32.
  - Heat: one recipe saw 89 °C under four requests until busy-waiting helper threads were moved
    to the efficient cores.
- **Abliterated copies in Mistral's native format exist** and should load unchanged, for example
  `mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated`. Not evaluated here.

**What is left that nobody has published: the switchless ring.** That, and independent
measurement of the tuned recipes, is where this repo can add something.
