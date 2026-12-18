# NemoChonk Flash on 4x DGX Spark: community sweep (outside the fork's code)

Fetched 2026-12-18 from about 18:10, unauthenticated, User-Agent `generic-client/1.0`.
Everything here is 1-2 days old and changing by the hour.

Reading guide:

- "Self-reported" means the author measured it on their own hardware and nobody independent has confirmed it. Almost every number below is self-reported, and many posts state AI assistance was used.
- No Mistral maintainer has replied on any SM12x thread I read (every commenter on fork PR #7 and issues #14, #20, #29 has `author_association: NONE`).
- Raw API responses are kept in `(not kept in this repo)`.

## Headline findings

1. **Flash already runs on four DGX Sparks at TP4 over RoCE**, by at least four independent people, using Mistral's fork plus a small SM12x patch. Stock single-stream decode is about 24-37 tok/s; tuned recipes report 43-57 tok/s. Sources in section 5.
2. **The fork needs exactly two kinds of change for SM121**: route the routed experts to Humming (the Hopper path) and let sparse MQA accept capability major 12. Sources in section 1.
3. **Multi-node needs `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0`**. The fused all-reduce + wide-residual path passes its capability gate on SM121 and then dies in `symm_mem.rendezvous`. Two people hit the crash; two other recipes switch it off or patch the gate. Sources in sections 1 and 5.
4. **Upstream vLLM merged the model today** (PR #75326, merged 2026-12-18T17:29:55Z). Upstream `main` still rejects SM12x in the sparse-MQA gate, so it needs a one-line patch. Sources in section 3.
5. **Weights are about 61-64 GiB per Spark at TP4**, leaving roughly 8-10 GiB free at `--gpu-memory-utilization` 0.79-0.82. Page cache from loading 258 GB of weights competes with the KV cache on unified memory. Sources in section 5.

---

## 1. GitHub issues and PRs on mistral/Mistral5-NemoChonk-Preview

Repo state: 31 issues+PRs, 43 stars, 15 forks, last push 2026-12-17T17:26:12Z, GitHub Discussions disabled.
https://api.github.com/repos/mistral/Mistral5-NemoChonk-Preview

Only PRs #1-#6 are closed (dependabot bumps, a README sync, a `mistral-common` pin). Every community PR is still open.
https://api.github.com/repos/mistral/Mistral5-NemoChonk-Preview/issues?state=all&per_page=100

### DGX Spark / GB10 / SM120 / SM121

- **PR #7, "Serve on SM12x (DGX Spark, RTX PRO) through the Hopper paths"** (draft, open). Three changes: `sparse_mqa.py` accepts capability major 12; `mxfp4_routed_experts.py` and `moe.py` route the 12.x family to the Hopper MXFP4 path (Humming, W4A16). The author states it was "not validated on hardware yet" and that "Flash (241 GiB) does not fit on a single Spark".
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7
- PR #7's stated reason SM12x cannot use the Blackwell path: "SM12x lacks the SM100 kernels (tcgen05 / TMEM), but the Hopper paths need none of them: sparse-MQA already falls back to Triton off SM100, and Humming supports SM75+ and runs the clamped ReLU2 activation."
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7
- **DGX Spark validation of PR #7 (Nano, TP1)**, self-reported: CUDA 13.0, torch 2.14.0+cu130, `TORCH_CUDA_ARCH_LIST="12.1"`, source build (DeepGEMM builds as `12.0f`). Experts auto-select `HummingIndexedExperts [w=float4e2m1, a=none]`; attention is `MISTRAL_SPARSE_MQA [kv_cache=fp8_ds_mla]` on the Triton path. Weights 58.4 GiB. About 25 tok/s single stream, 164 tok/s aggregate at concurrency 16. MTP-3 mean acceptance length 2.17. GSM8K first 100: 95.0%. Caveat from the author: tested with a community finetune of Nano.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7#issuecomment-7823075522
- **Multi-node Spark report on PR #7 (TP=2, "my cluster")**, self-reported. Two workarounds were needed:
  - `runai_model_streamer` missing at first boot (see issue #17 below). The commenter notes "an aarch64 wheel exists".
  - "Fused CuTe-DSL TP all-reduce warmup breaks on SM12x": boot died at `warmup_fused_allreduce_wide_residual` -> `symm_mem.rendezvous` -> `RuntimeError: Failed to send fd`, right after `SymmMemCommunicator: Device capability 12.1 not supported`. The gate `is_fused_allreduce_wide_residual_enabled` only excludes capability major < 10, so SM121 passes it. Workaround: `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0`. TP1 never reaches this path, so single-node validation cannot catch it.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7#issuecomment-7827261094
- **Issue #14, "Support SM120 (RTX PRO 6000 Blackwell) for Mistral 5 Nano MXFP4 experts"** (open). Stock failure on SM120: `NotImplementedError: ML5 MXFP4 CuTe experts: kernel does not support current device cuda`. Root cause given: `FlashInferCuteDSLMxfp4Experts._supports_current_device()` returns true only for capability 100 or 103.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/14
- Issue #14 comment (RTX PRO 6000, SM120, Nano, PR #7 overlaid on the `vllm/vllm-openai:nightly-5443de9e...` image): 77 tok/s at concurrency 1, 1049 tok/s total at 64. The commenter set `VLLM_ENABLE_CUDA_COMPATIBILITY=1` because the host driver was CUDA 13.0. "TTFT climbs quickly with concurrency" on the GDP prefill fallback.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/14#issuecomment-7822889266
- PR #7 comment (RTX PRO 6000 Max-Q, SM120): `--moe-backend b12x` cannot serve these experts yet "because b12x has no `CLAMPED_RELU2_NO_MUL` epilogue".
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7#issuecomment-7821336204

### Open SM12x performance PRs (all measured on RTX PRO 6000 SM120 with Nano, none on a Spark)

- **PR #19**: prefer b12x over CUTLASS for MXFP8 linears on SM12x. CUTLASS `mm_mxfp8` reaches about 250 GB/s at decode row counts; b12x reaches 1.4-2.1 TB/s. +22% decode at concurrency 1. Available without the PR via `--kernel-config.linear_backend_per_quant '{"mxfp8": "b12x"}'`. This only matters where there are MXFP8 linears; Flash ships its trunk in BF16 (see section 5).
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/19
- **PR #18**: allow `draft_lm_head_quantization` with an fp32 target head. The 262144 x 3072 BF16 `lm_head` is read once per draft token by the MTP drafter. `nvfp4` draft head: +15% at concurrency 1. Output distribution is unchanged because the target head still verifies in fp32.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/18
- **PR #23**: enable the CuTe-DSL `ll_bf16_gemm` for `GateLinear` and the GDP `w_decay_beta` projection on capability family 120. Stock code excludes family 120 and falls back to cuBLAS.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/23
- **PR #25**: `SKINNY_GEMM_PLANS_BY_CAPABILITY` "had measured plans for SM100/SM103 and SM121 but no SM120 entry". So the fork already carries SM121-tuned skinny-GEMM plans.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/25
- **PR #26**: FLA decode tile `BV=8` on SM12x for GDP's `K=128, V=64` shape. Bit-identical output, 24.53 us -> 12.29 us in a microbenchmark. Tuned for 188 SMs on the RTX PRO 6000, not for GB10.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/26
- **PR #15**: fused Triton GDP Householder decode for GPUs without FlashInfer's Cake GDP kernel. Names `decay_lower_bound` (used by Flash) as one of the cases that falls back to the slow path today.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/15
- **PR #21**: compute GDP log decays and betas in one kernel on the FLA path, +8% decode at concurrency 1 on SM120.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/21
- **Issue #20**: Nano's GDP projections (`wqkv_gate`, `o_proj`) are stored BF16 without `qscale_weight`. Quantising them online to MXFP8 gave +12% decode at concurrency 1 on SM120, with GSM8K 391/400 vs 390/400. A B200 follow-up found that also quantising `lm_head` triples the NLL delta and breaks a tool-JSON check, so `lm_head` should stay BF16.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/20
  https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/20#issuecomment-7843809581

### Other architectures (fallback evidence)

- **PR #16**: SM80/SM89 via Marlin/Humming plus bitwise E4M3FN emulation in the Triton sparse-MQA kernels. States the fork "currently gates execution to SM90/SM100 (and SM12x in #7)".
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/16
- **PR #13**: ROCm (RDNA 4) via a fused MXFP4 Triton MoE and Triton sparse MQA. States "nearly all of the model's building blocks (FLA GDP linear attention, Triton sparse MQA, ...)" already work off NVIDIA.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/13

### Build and startup problems

- **Issue #17** (seen on DGX Spark): `runai_model_streamer` is required at startup even with `--load-format mistral` on a local checkpoint. Fixes proposed in PR #22 (local directories) and PR #31 (also HF Hub repo IDs).
  https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/17
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/22
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/31
- **Issue #30** (B200): source builds need GCC >= 13, `clang` and `libdw-dev`, none of which the README lists. Also a deadlock at concurrency 64 with `VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1` on FlashInfer 0.7.6.post1. That overlap path is the CuTe-DSL side stream, which is not used with Humming.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/30
- **Issue #29** (B200): `run_gdp_fwd` falls back from the C++ launcher to Python. Root cause is in `NVIDIA/cudnn-frontend`. Only relevant where cuDNN GDP prefill runs, which is not SM12x (section 4d).
  https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/29

---

## 2. Hugging Face

### Flash repo discussions (7 total)

https://huggingface.co/api/models/mistralai/NemoChonk-Flash-422B-A24B-Preview/discussions

- **#11, "Mistral 5 Flash on 4x DGX Spark (TP4): measured numbers"**. Details in section 5.
  https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/discussions/11
- **#14**: a request for STBLarge (single-Spark out-of-core engine) to support Flash. A request only; no support claimed.
  https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/discussions/14
- **#13**: a request for a Basalt NVFP4 pack of Flash. Unanswered.
  https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/discussions/13

### Nano repo discussions (35 total; I read 8 of the relevant ones)

https://huggingface.co/api/models/mistralai/NemoChonk-Nano-95B-A7B-Preview/discussions

- **#43**: Nano on one DGX Spark at "34-54 TPS", 262K context, as a Docker Compose file on the `vllm/vllm-openai:nightly-5443de9e...` arm64 image plus the fork at `16916ca8` and a community kit.
  https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/discussions/43
- **#32**: `sm120_patch.sh`, validated by its author on 6 and 8 RTX 5060 Ti 16 GB cards. Requires `TORCH_CUDA_ARCH_LIST="12.0"` builds and `humming-kernels[cu13]==0.1.20`.
  https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/discussions/32
- **#42**: the Hopper quick-start with `--no-build-isolation` is missing `torch`, `setuptools-scm` and git tags.
  https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/discussions/42
- **#33**: an independent C++/CUDA NVFP4 port on one RTX 5090.
  https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/discussions/33

### Flash derivatives (from `search=NemoChonk-Flash`, `search=422B` and the `base_model` filter)

https://huggingface.co/api/models?search=NemoChonk-Flash&limit=100
https://huggingface.co/api/models?filter=base_model:mistralai/NemoChonk-Flash-422B-A24B-Preview&limit=100

| Kind | Repo | Notes |
|---|---|---|
| Spark recipe (no weights) | `willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM` | Dockerfile, 13 patches, start script. Section 5. https://huggingface.co/willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM |
| Abliterated, Mistral native format | `mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated` | 240.6 GiB. "The files, format and quantization layout match the original ... so it loads anywhere the original loads." 64 BF16 tensors edited; routed experts bit-identical. Refusals 99 -> 6 of 100, KL 0.015 (self-reported). https://huggingface.co/mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated |
| Abliterated, vLLM | `OBLITERATUS/NemoChonk-Flash-422B-A24B-OBLITERATED` | 240.6 GiB, same shard layout. https://huggingface.co/OBLITERATUS/NemoChonk-Flash-422B-A24B-OBLITERATED |
| Uncensored | `Xylolabs/...-Uncensored`, `silkcompute/...-Uncensored`, `lijiayujijinhui/...-OBLITERATED` | Not read. https://huggingface.co/api/models?search=NemoChonk-Flash&limit=100 |
| NVFP4 re-quant | `Xylolabs/NemoChonk-Flash-422B-A24B-Preview-NVFP4` | Larger than the original (269.85 GB): experts go from MXFP4 to NVFP4, the trunk stays BF16. Card targets "4x NVIDIA B200 or NVIDIA H200". No memory saving for Sparks. https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-NVFP4 |
| Pruned + MXFP8 trunk | `nivvis/NemoChonk-Flash-Preview-REAP-283B-A24B-MXFP8` | 158.5 GiB. 34% of routed experts removed (512 -> 336); trunk quantised to MXFP8 in Nano's schema; experts bit-identical. Top-1 agreement with the BF16 original 88.52% (self-reported), so it is lossy. The same card reports the unpruned MXFP8-trunk variant at 228.4 GiB and 96.35% top-1. https://huggingface.co/nivvis/NemoChonk-Flash-Preview-REAP-283B-A24B-MXFP8 |
| GGUF | `ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF` | MXFP4 variant about 237.6 GiB in 3 shards (keeps the original expert weights); IQ2_M variant about 146.9 GiB. Both include the MTP head. https://huggingface.co/ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF |
| GGUF (others) | `mrfakename`, `magnitudedev`, `Xylolabs`, `lmstudio-community`, `mvid`, `Baekpica`, `DevQuasar`, `antirez/mistral-5-flash-gguf`, `OBLITERATUS/...-GGUF` | Not read. https://huggingface.co/api/models?search=NemoChonk-Flash&limit=100 |
| MLX | `Hygaard/...-MLX-256GB`, `MrKingLollipop/...`, `mlx-community/...-oQ4e-mtp`, `Xylolabs/...-MLX-{2,3,4}bit` | Apple only. Same URL. |
| Other engines | `RTorney/...-Strata-Q148` (155.2 GiB), `Xylolabs/...-Strata-tt-model`, `EuLocal-Ai/...-IQ8R-Radiance`, `WaveCut/...-NInfer-all`, `Pearcenator/...-IQR-V4-RAD` | Not vLLM. Same URL. |

Nano derivatives are far more numerous (GGUF from unsloth, ggml-org, lmstudio-community; MLX; Basalt packs; `Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw`; `sojufx/...-NVFP4`; `davidflanagancomm/...-FP8`; several abliterated variants).
https://huggingface.co/api/models?search=NemoChonk&limit=100

---

## 3. Other engines

### Upstream vLLM

- **PR #75326, "[Model] Add Mistral 5 NemoChonk (Nano and Flash)"**, by a vLLM member, **merged 2026-12-18T17:29:55Z**. Tested on B300 and H200 only; "Not tested: H100, Flash with the FlashMLA kernels, TP8, data parallel, DCP, and AMD". Uses "a fused all-reduce + residual kernel by default on multi-GPU Blackwell".
  https://github.com/vllm-project/vllm/pull/75326
- Upstream `main` after the merge still has `return capability.major in (9, 10)` in `MistralSparseMQABackend.supports_compute_capability`.
  https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py
- **DGX Spark test of the upstream PR head** (Nano, TP1, self-reported): after commit 228b28c "routed the experts through the standard MXFP4 oracle", only the sparse-MQA line needs patching. Built on `vllm/vllm-openai:nightly` with `VLLM_USE_PRECOMPILED=1`; "The PR touches no `csrc/`, so nothing compiled is missing." The oracle auto-picks `MarlinExperts` on SM12x; `--moe-backend humming` is faster (195 vs 160 tok/s at 16 concurrent; 2,802 vs 1,679 tok/s prefill on a 32K prompt; single-stream equal at about 26 tok/s). "Decode is bandwidth-bound on GB10 (~273 GB/s)".
  https://github.com/vllm-project/vllm/pull/75326#issuecomment-7828503658
- **PR #75384** (open): prefer b12x over CUTLASS for MXFP8 linears on SM12x. Upstream twin of fork PR #19.
  https://github.com/vllm-project/vllm/pull/75384
- **PR #75378** (open): quantised draft `lm_head` with an fp32 target head. Upstream twin of fork PR #18.
  https://github.com/vllm-project/vllm/pull/75378
- **PR #75503** (open, draft): SM12x default split-K for `ll_bf16` and enable it for all router shapes.
  https://github.com/vllm-project/vllm/pull/75503
- Also open: #75369 (HiSparse support for Mistral sparse MQA), #75400 (ROCm), #75567 (Intel XPU).
  https://api.github.com/search/issues?q=NemoChonk+repo:vllm-project/vllm

### llama.cpp

- **PR #35028, "model : add Mistral NemoChonk Nano and Flash support"**, merged 2026-12-17T22:02:16Z. Flash on CUDA passed tool-call and OCR checks, but the longest verified retrieval was 8K and there was "No paired result" for decode speed. Flash on Metal: 10.87 tok/s baseline, 17.75 with MTP.
  https://github.com/ggml-org/llama.cpp/pull/35028
- **PR #35052**, built-in MTP head in the GGUF, merged 2026-12-18T00:21:20Z.
  https://github.com/ggml-org/llama.cpp/pull/35052
- **PR #35025** (open): recurrent replay in GDP layers so rejected MTP drafts roll back in place.
  https://github.com/ggml-org/llama.cpp/pull/35025
- Also open: #35124 (CUDA: vectorise `gated_delta_net_cuda`), #35129 (ROCm bug).
  https://api.github.com/search/issues?q=NemoChonk+repo:ggml-org/llama.cpp

### SGLang

- **PR #59290** (open, by a contributor): full support for Nano and Flash, tested on GB300.
  https://github.com/sgl-project/sglang/pull/59290
- **PR #59418** (open): "Add Triton GDP backend for SM80/SM89/SM120 and ROCm". Also #59277 and #59396 (AMD MI355X).
  https://api.github.com/search/issues?q=NemoChonk+repo:sgl-project/sglang

### TensorFold (ashhart/TensorFold)

- **PR #10362** (open, external contributor): a standalone Zig + CUDA `sm_121a` engine "for Mistral 5 NemoChonk Nano ... and Flash". All measured numbers are Nano on one Spark (63.96 tok/s single stream "lossless", vs a stated vLLM `sm_121` baseline of 24.43). Flash is mentioned only through "`O_DIRECT` async NVMe expert streaming (`--ssd-experts`) for 422B Flash". No Flash numbers, no multi-node.
  https://github.com/ashhart/TensorFold/pull/10362
- PR #10229 (closed, not merged): an earlier draft `sm_121` Nano engine. Issue #10292 and PR #10335 are Metal only.
  https://github.com/ashhart/TensorFold/pull/10229
  https://api.github.com/search/issues?q=NemoChonk+repo:ashhart/TensorFold

### Basalt (jesdga95/basalt)

- Nano only. Issue #3014 (open) and PR #3018 (closed, not merged) plus follow-ups. Developed on an RTX 5090.
  https://github.com/jesdga95/basalt/pull/3018
  https://api.github.com/search/issues?q=NemoChonk+repo:jesdga95/basalt

### exllamav3

- One feature request for Nano (issue #789, open). A contributor comments "turboderp is already working on it". Nothing for Flash.
  https://github.com/turboderp-org/exllamav3/issues/789

### New Spark-specific repos (GitHub repository search, 58 hits for "NemoChonk")

https://api.github.com/search/repositories?q=NemoChonk&per_page=100&sort=updated

Flash on Sparks:

- `tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark`: the first four-Spark recipe. Section 5.
  https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark
- `ericlewis/spark-nemochonk`: TP4 and TP8 stack, built on `christopherowen/spark-ds41f` and `christopherowen/dgx-spark-networking`. Section 5.
  https://github.com/ericlewis/spark-nemochonk
- `benjaminpetit/nemochonk-gb10`: the minimal GB10 Docker image (three patched checks, no CUDA compilation).
  https://github.com/benjaminpetit/nemochonk-gb10
- `GaetanLepage/nemochonk.nix`: Nix flake for Nano and Flash with vLLM. README not read.
  https://github.com/GaetanLepage/nemochonk.nix

Nano on Sparks (README descriptions only, not read): `tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark` (17 stars), `nepenth/mistral-5-nano-dgx-spark` (TP2 RoCEv2), `claidler/nemochonk-nano-95b-dgx-spark` (TP2 RoCEv2), `totally-tim/chonkengine-dual-sparks` (TP2 C++ engine), `lastingchild/m5-nano-spark`, `sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark`, `ZackO2o/NemoChonk-Nano-95B-DGXSpark`, `davidkinnes/...`, `dedene/...`, `prestonlogan/...`, `Enntity/sparkchonk`, `sxuff/mistral5-nano-single-spark`, `primalrin/hibana-mistral-gb10`, `WaxacaBytes/vllm-nemochonk-spark-ai-hub`.
https://api.github.com/search/repositories?q=NemoChonk&per_page=100&sort=updated
https://api.github.com/search/repositories?q=%22Mistral+5%22+spark&per_page=50

---

## 4. Kernel portability facts

### (a) Humming on SM120/SM121

- **Yes, it runs.** The Humming README: "every NVIDIA architecture from SM75 (Turing) onward, including Hopper, Blackwell (SM100/103/110/120/121), and Rubin". PyPI ships a `manylinux_2_28_aarch64` wheel (0.1.21.post1). Kernels are JIT-compiled and need "only PyTorch and a CUDA compiler (NVCC or NVRTC)".
  https://pypi.org/pypi/humming-kernels/json
- Activation limits from the same support matrix: BF16 activations SM80+, FP8 (e4m3) activations SM89+, FP4 (e2m1) activations SM100+. "MoE W4A8 / W4A4 | SM120 / SM121 | Ahead of FlashInfer CUTLASS at most tested points."
  https://pypi.org/pypi/humming-kernels/json
- **The fork's Humming experts class is gated only at SM75+**: `HummingIndexedExperts._supports_current_device()` is `has_humming() and platform.is_cuda() and platform.has_device_capability((7, 5))`.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py#L608-L614
- **What blocks SM12x is the model-level routing, not Humming.** The fork selects Humming only when `is_device_capability(90)` in `moe.py` and `mxfp4_routed_experts.py` (shown as the removed lines in the three-file diff). Separately, `hpc_moe.py` is gated to exactly capability 90.
  https://github.com/vllm-project/vllm/pull/75326#issuecomment-7823604545
  https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/vllm/model_executor/layers/fused_moe/hpc_moe.py#L76
- On SM12x the Humming path runs **W4A16** (BF16 activations): the startup log reads `HummingIndexedExperts [w=float4e2m1, a=none]` on both SM120 and SM121. One recipe author notes this "should be at least as accurate, but it is slower" than the checkpoint's MXFP8 activations.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7#issuecomment-7823075522
  https://github.com/benjaminpetit/nemochonk-gb10

### (b) FlashInfer CuTe-DSL fused MoE (`cute_dsl_fused_moe`, W4A8)

- **SM100/SM103 only for W4A8.** FlashInfer's wrapper docstring: "Supported architectures: SM100, SM103, and SM107. W4A8 and W8A8 are limited to SM100 and SM103." The decorator is `@supported_compute_capability([100, 103, 107])`.
  https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/fused_moe/cute_dsl/fused_moe.py#L1517-L1518
  https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/fused_moe/cute_dsl/fused_moe.py#L1556
- The same file: "ClampedRelu2 needs the SM100/SM103 gather GEMM1 epilogue: W4A16 and the Rubin (SM107) NVFP4 kernels do not implement it."
  https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/fused_moe/cute_dsl/fused_moe.py#L154-L156
- The fork's wrapper matches: `_supports_current_device()` requires `is_device_capability(100)` or `(103)`.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/vllm/models/mistral/mistral_large5/nvidia/flashinfer_cutedsl_mxfp4_moe.py#L253-L261
- **FlashInfer does have a separate SM120/SM121 MoE**: `b12x_moe.py`, "B12x fused MoE API for SM120/SM121", `@supported_compute_capability([120, 121])`. Its docstring lists SiLU and ReLU2 activations, not the clamped ReLU2 this model uses.
  https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/fused_moe/cute_dsl/b12x_moe.py
- The fork's b12x doc: "b12x provides CUDA kernels for NVIDIA SM120 and SM121 GPUs. It ships with FlashInfer (`flashinfer-python>=0.7.2`)". The MoE backend supports "Tensor-parallel MXFP4 weights with BF16 or MXFP8 activations" and "does not support expert parallelism".
  https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/docs/features/quantization/b12x.md
- A community patch maps `CLAMPED_RELU2_NO_MUL` onto b12x as `clamped_relu2` with `relu2_clamp_scale`, using a newer b12x from `local-inference-lab/flashinfer@cb71676c`. The same recipe still launches with `--moe-backend humming`.
  https://huggingface.co/willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM/blob/main/patches/0006-b12x-experts-clamped-relu2.patch
  https://huggingface.co/willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM/blob/main/start-rank.sh

### (c) CUTLASS block-scaled FP4/FP8 GEMM on SM120

- **Yes.** CUTLASS ships `sm120_blockscaled_mma_tma.hpp` and examples 79a-79d "for the NVIDIA Blackwell SM120 architecture", using "the new Block Scaled Tensor Core MMA Instructions (mma.sync.aligned.block_scale)". Stated limits on RTX 50: no TMA multicast (cluster shape must be 1x1x1), no dynamic datatypes.
  https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu
  https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp
- **SM121 explicitly**: the changelog has "Support for Blackwell SM121 kernels for DGX Spark GPUs. Share the major codes with Blackwell SM120 kernels." and "Block Scaled MMA for SM120 now works on Spark". Example 79c guards on `CUTLASS_ARCH_MMA_SM120_SUPPORTED || CUTLASS_ARCH_MMA_SM121_SUPPORTED` and says CUDA 12.9 or newer is needed for SM121.
  https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md
  https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79c_blackwell_geforce_mixed_mxfp8_mxfp6_bf16_gemm.cu
- Observed on a real GB10: upstream vLLM loaded Nano's 88 MXFP8 linears on `FlashInferCutlassMxfp8LinearKernel` on `sm_121`.
  https://github.com/vllm-project/vllm/pull/75326#issuecomment-7828503658

### (d) cuDNN "Frost" linear-attention engine on SM121

- **No.** The fork's own docstring: "the Frost engine of nvidia-cudnn-frontend ... Frost runs on SM100, SM103 and SM107 only." The gate is `self.prefills_in_cudnn = _HAS_CUDNN_GDP and current_platform.is_device_capability_family(100)`.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/vllm/models/mistral/mistral_large5/nvidia/gdp.py#L245-L247
  https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/vllm/models/mistral/mistral_large5/nvidia/gdp.py#L705-L707
- cuDNN frontend agrees: `GdnFrostEngine` is "the default GDN engine on SM100 / SM103 / SM107, declining elsewhere", and the GDP family registers only Frost engines (`gdp_frost`, `gdp_summary_frost`), with no Hopper or other fallback.
  https://github.com/NVIDIA/cudnn-frontend/blob/main/python/cudnn/linear_attention/frost/gdn_engine.py
  https://github.com/NVIDIA/cudnn-frontend/blob/main/python/cudnn/linear_attention/__init__.py
- The fork also disables the low-latency BF16 decay/beta GEMM on SM12x: it requires capability (9, 0) or family 100. Fork PR #23 proposes adding family 120.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/vllm/models/mistral/mistral_large5/nvidia/gdp.py#L754-L758
- Observed on four GB10s with Flash: "40 GDP layers use `GDN_ATTN` (FLA path; Cake off; cuDNN prefill off)".
  https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark/blob/HEAD/docs/NOTES.md

### (e) FLA (flash-linear-attention)

- **Nothing arch-specific.** The README: "All implementations are platform-agnostic and verified on NVIDIA, AMD, and Intel hardware", and the project describes itself as "A Triton-Based Library". Backend extras are `[cuda]`, `[rocm]`, `[xpu]`, `[npu]`, `[cpu]`.
  https://github.com/fla-org/flash-linear-attention/blob/main/README.md
- The fork vendors a copy under `vllm/third_party/flash_linear_attention/`, so the pip package is not required.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/vllm/third_party/flash_linear_attention/__init__.py
- FLA's default decode tile is tuned for neither SM12x part (fork PR #26, measured on SM120 only).
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/26

### Multi-node all-reduce (not asked, but decisive for Sparks)

- Upstream FlashInfer `main` contains `b12x.comm.roce` ("RoCEnante"): "one-shot all-reduce and all-gather over RoCE for multi-node TP. Target: clusters of DGX Spark nodes joined by their ConnectX-7 200 GbE ports, one GPU per node. The GB10's unified memory lets the NIC RDMA-write straight into pinned host memory that the GPU kernel then reads in place, so no GPUDirect RDMA (dmabuf/peermem) support is required." `archs=("sm121a",)`, `since="1.3.0"`.
  https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/experimental/b12x/comm/roce/__init__.py
- The fork's `SymmMemCommunicator` logs "Device capability %s not supported" when the capability is absent from its size table, which is the message seen on 12.1.
  https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/vllm/distributed/device_communicators/symm_mem.py#L62-L75

---

## 5. Reports of Flash on DGX Spark clusters, with numbers

All self-reported. The "stock" figures disagree with each other because the prompts, temperatures and metrics differ; treat them as a range.

### A. HF discussion #11 (HanktheAssistant), 2026-12-17

https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/discussions/11

- Setup: stock weights at `bc99044e`, TP4 with one node per rank, fork `16916ca8` on vLLM `nightly-5443de9e` plus the `benjaminpetit/nemochonk-gb10` patch (`ead53fb`), MTP 3, max model length 131072.
- Single stream: 25.23 and 24.53 tok/s decode. TTFT 1020.66 ms and 631.79 ms.
- 4 streams: 62.41 and 67.13 tok/s aggregate, about 17-18 tok/s per stream.
- Prefill: 4K at 1225.71 / 1757.83 / 1789.13 tok/s; 8K at 1914.72 / 1908.02 / 1920.32 tok/s.
- Memory: weights 62.47 GiB per node. Peak not recorded.
- Coding check 11/12 tasks.
- Gotchas: nodes first talked over the LAN instead of the fabric (fixed with `VLLM_HOST_IP` per node); fused all-reduce + wide-residual failed (fixed with `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0`); the Mistral tokenizer rejects `chat_template_kwargs` with HTTP 400.

### B. tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark, tested 2026-12-17

https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark
https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark/blob/HEAD/docs/NOTES.md

- Setup: one ConnectX-7 port per node at 200 GbE RoCE v2 through one switch, one subnet. Weights on rank 0, shared read-only over NFS on the fabric. Driver r580, CUDA 13.0. Container `nvcr.io/nvidia/pytorch:26.07-py3`; libraries bind-mounted from the `vllm/vllm-omni:nightly-f6e0087...` rootfs (torch 2.14.0+cu132, flashinfer 0.7.6.post1 with an sm121a JIT cache, humming 0.1.20, triton 3.8.0, NCCL 2.30.7). Fork at `16916ca8`, editable install on the precompiled kernels.
- Backends on SM121 for Flash (from the notes): 36/36 MoE layers on `HummingIndexedExperts`; all trunk linears `UnquantizedLinearMethod` (BF16); 12 MQA layers on `MISTRAL_SPARSE_MQA` (Triton); 40 GDP layers on `GDN_ATTN` (FLA); 12 indexers on `DEEPSEEK_V32_INDEXER`.
- "`--dtype bfloat16` is required. Without it the dtype is inferred as float32 from the F32 router biases."
- vLLM switches used: `--disable-custom-all-reduce`, `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0`, `VLLM_ALLREDUCE_USE_SYMM_MEM=0`.
- **Stock path** (SM121 dispatch fix only, GMU 0.82): 36.8 tok/s decode for one user at temp 0; 27.2 per user / 48.2 combined at 4 users; end-to-end 24.8 tok/s over 400 tokens; TTFT 0.57 s; weights 63.95 GiB per rank; KV pool 2,968,768 tokens at 1M context; lowest free memory 8.4 GiB (head) / 9.4 GiB (workers); MTP mean acceptance length 2.85-3.04.
- First boot took 571 s: about 2 minutes NCCL init, 126 s weight load, 102 s engine init, then graph capture.
- **Tuned default** (online MXFP8 trunk on b12x, MXFP8 `lm_head` sharded over 4 ranks, one-shot RoCE RDMA all-reduce, MTP 3, GMU 0.79): 55.3 tok/s decode; 38.6 / 71.5 at 4 users; end-to-end 42.0 tok/s; weights 60.92 GiB per rank; KV pool 3,392,153 tokens; GSM8K-50 49/50; 17/17 functional checks.
- All-reduce timing inside a CUDA graph, four nodes, BF16: NCCL 120.3 us vs one-shot RoCE 13.2 us at 1 x 5632; 153.7 vs 27.3 us at 4 x 5632.
- Memory notes: GMU 0.82 with all changes left the head at 6.15 GiB free, so the default dropped to 0.79. A boot-time flusher drops the page cache above 16 GiB because "on GB10 the page cache and the GPU share one memory pool". `MAXLEN=262144` shrinks the sparse-MQA prefill workspace from 2.0 to 0.5 GiB.
- Stated limits: exactly four nodes; `reasoning_effort: "none"` returns HTTP 400; not tested near 1M tokens, with more than 4 users, with the second rail, or for logit agreement against the stock path.

### C. willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM, measured 2026-12-18

https://huggingface.co/willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM

- A Dockerfile on the official vLLM nightly (pinned by digest) plus upstream PRs 75326, 75384, 75378 and small patches. "Python files only, nothing compiled here." So it is built on **upstream vLLM**, not the fork.
- One coding request: 26 -> 43-44 tok/s. One prose request: 24 -> 39-42 tok/s. 4 coding requests: 72 -> 87-88 tok/s total. 16 coding requests: 179 tok/s total.
- Accuracy: GSM8K (1,319) 97.42% vs 97.65% at Mistral's precision; MMLU-Pro (600) 87.67% vs 87.17%.
- "26 to 30 GB of memory left on each Spark". Ready about 9 minutes after start.
- Where the speed comes from: BF16 layers converted to MXFP8 at load plus an NVFP4 draft head (26 -> 32 tok/s); RDMA all-reduce plus MXFP8 linear attention (-> 44). RDMA path 22 us vs NCCL 65 us for small sums.
- "Mistral ships Nano's matching layers in MXFP8 but Flash's in BF16." The conversion rule reproduces all 40.8 million of Nano's shipped scales.
- Launch flags (`start-rank.sh`): `--tensor-parallel-size 4 --nnodes 4 --node-rank R --master-addr ... --distributed-executor-backend mp --max-model-len 1048576 --kv-cache-memory-bytes 16GiB --gpu-memory-utilization 0.80 --max-num-seqs 16 --max-num-batched-tokens 8192 --moe-backend humming`, MTP 3 with `draft_lm_head_quantization: nvfp4`. So multi-node here is vLLM's own `--nnodes/--node-rank` with the `mp` backend, not Ray.
  https://huggingface.co/willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM/blob/main/start-rank.sh
- NCCL environment in the same script: `NCCL_NET=IB`, `NCCL_IB_ROCE_VERSION_NUM=2`, `NCCL_IB_GID_INDEX=3`, `NCCL_IB_MERGE_NICS=0`, `NCCL_CROSS_NIC=0`, `NCCL_NVLS_ENABLE=0`, `NCCL_CUMEM_ENABLE=0`.
- Patch `0007` changes the fused all-reduce gate from `< 10` to `!= 10`, the code fix for the hazard in section 1.
  https://huggingface.co/willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM/blob/main/patches/0007-no-nvlink-path-on-sm12x.patch
- Patch `0013` keeps the load-time MXFP8 conversion on the CPU "where CPU and GPU share one memory (DGX Spark)".
  https://huggingface.co/willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM/blob/main/patches/0013-trunk-mxfp8-on-cpu-for-integrated-gpus.patch
- **Thermal**: `cool.sh` moves busy-waiting helper threads to the GB10's efficient cores; "with it, node 0's chip peaked at 74 C under 16 requests; without it, it reached 89 C under four." Long prompts keep "all four machines at full load for minutes".
  https://huggingface.co/willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM/blob/main/cool.sh
- A memory guard kills the engine below 10 GiB `MemAvailable`, because "a machine that runs out stops answering even ssh".

### D. ericlewis/spark-nemochonk (TP4 and TP8)

https://github.com/ericlewis/spark-nemochonk

- Lower confidence: 0 stars, no third-party confirmation, and some presets are lossy (MoE top-k pruning, lenient speculative rejection). The README labels online NVFP4 of the trunk and `lm_head` as "Lossless", meaning no expert pruning.
- Baseline, 4 Sparks: 23.7-25.9 tok/s single stream, 63.8 at 4 concurrent, 90.9 at 8; 4K-prompt TTFT 5.41 s.
- 4 Sparks, "Stage J4a-clean" (NVFP4 trunk and `lm_head`, MTP 3): 57.60 tok/s, 116.89 at 4 concurrent, 199.3 at 8; weights about 57.1 GiB per rank; GSM8K-50 49/50.
- 8 Sparks, "Stage L4": 82.78 tok/s, 31.68 GiB per rank. Switching the one-shot RoCE path on at TP8 gave 2.18x over NCCL (37.88 -> 82.78 tok/s).
- A dynamic per-tensor-scaled NVFP4 prefill path regressed a long-context needle check (16/17).

### Nano on a Spark, for scale

- Stock route, one Spark: about 25-27 tok/s single stream, 160-195 tok/s at 16 concurrent, 55.9-58.4 GiB weights.
  https://github.com/vllm-project/vllm/pull/75326#issuecomment-7828503658
  https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7#issuecomment-7823075522
- NVIDIA developer forum thread (20 posts): Nano only. One user reports about 70 tok/s on a single Spark (ASUS variant) with a tuned community recipe. NVIDIA staff, asked for a `spark-vllm-docker` recipe for Flash: "Yes, once we have at least some optimizations in place."
  https://forums.developer.nvidia.com/t/mistral-5-nano-and-flash-released/392680

---

## Not found

- **Any response from Mistral maintainers** on SM12x, DGX Spark or multi-node, in the fork's issues/PRs (#7, #14, #20, #29) or in the HF threads I read (Flash #9, #11, #13, #14; Nano #26, #28, #32, #33, #39, #42, #43, #44).
- **Any fork issue or PR about Ray.** The Flash-on-Spark recipes use vLLM's `--nnodes/--node-rank` with `--distributed-executor-backend mp`.
- **A dedicated fork issue about aarch64 builds.** aarch64 appears only in passing (the precompiled nightly image has an arm64 build; Humming has an aarch64 wheel).
- **An upstream vLLM PR that adds capability major 12 to the sparse-MQA gate.** Searched `NemoChonk`, `mistral_large5` and `"Mistral 5" SM12x` in vllm-project/vllm.
- **Flash on two Sparks.** Three people ask (HF Flash #11, the NVIDIA forum thread, `totally-tim/chonkengine-dual-sparks` issue #3); nobody reports it. The pruned 158.5 GiB REAP variant targets 2 x 96 GB cards, not Sparks.
- **EXL3, AWQ or FP8 re-quantisations of Flash.** Only Nano has an EXL3 quant.
- **A Spark-specific weight pack for Flash.** The Spark repos are recipes that convert at load time.
- **Flash numbers on TensorFold, Basalt or exllamav3.** TensorFold PR #10362 names Flash but measures only Nano.
- **Anything in TensorRT-LLM, mistral.rs, christopherowen/spark-ds41f or flashinfer-ai/flashinfer issues** (GitHub issue search for "NemoChonk" returned 0 in each).
- **A statement that cuDNN Frost GDP supports SM120/SM121.** The code says SM100/SM103/SM107.
- **Humming SM121 benchmark numbers for this model's expert shapes** from the Humming project itself. PR #7's author asked the same question and got only community answers.
- **Reddit.** `reddit.com/search.json` returned HTTP 403 to the unauthenticated client, so Reddit was not searched.
- **Long-context (near 1M tokens) results for Flash on Sparks.** The longest tested prompt I found is 163,000 tokens (report C).
- **Independent confirmation of any tuned-recipe number.** Reports B, C and D each measure only their own stack.
