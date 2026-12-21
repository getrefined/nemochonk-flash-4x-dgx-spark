# `ring-s8`: `b12x 84fa0d61`, lossless BF12 head, `b12x` MoE & GDP prefill, and block verification

2026-12-21. Optimization sweep on the four-Spark switchless RoCEv2 ring (`kernel 7.0.0-1027`,
`driver 580.196.07`) targeting both prefill throughput and decode tok/s while keeping
perplexity strictly within **+1.00%** (95% CI upper bound) of the BF16 stock reference
(`ring-det`) on both prefill and decode paths.

## What changed vs `ring-s7`

- **Vendored `b12x` upgraded from `cb71676c` (Dec 17) to `84fa0d61` (Dec 20, +65 commits)**
  (`image/flashinfer/b12x-84fa0d61.tar.gz`), bringing SM121 `clamped_relu2` W4A8 MoE tuning
  (`#558`, `#598`, `#600`, `#611`, `#612`, `#618`, `#623`), SM121 MXFP8 GEMV/Stream-K tuning
  (`#547`, `#609`, `#614`, `#620`), SM121 GDP prefill/decode (`#601`, `#613`), and bit-exact
  lossless BF12 + CSR Tensor-Core GEMV (`#607`).
- **7 opt-in patches (`0110`–`0116`)** built into `spark-m5f:ring-s8` alongside `0006`:
  - `0110`: FlashInfer PR `#11043` integer-op UE8M0 scale conversion fix for SM12x MXFP8 A16.
  - `0111`: `VLLM_ML5_LM_HEAD_BF12=1` bit-exact lossless BF12 + CSR Tensor-Core GEMV for the
    unquantised BF16 `lm_head` (`M <= 128`, pre-compiled across all 16 M-tile buckets before
    CUDA-graph capture; cuBLAS fallback above 128).
  - `0112`: `VLLM_ALLREDUCE_B12X_ROCE_PIPE_BYTES` (tested via `deploy/probe.sh` and left off).
  - `0113`: `VLLM_ML5_MXFP8_CUDNN_PREFILL_M` (tested and left off).
  - `0114`: `VLLM_ML5_OVERLAP_SHARED_EXPERTS=1` side-stream overlap of `shared_experts` with
    routed-expert all-reduce, norm, and sharded up-projection.
  - `0115`: `MistralLarge5MTP.get_top_tokens` + hybrid 2/3-bit Humming draft `lm_head`
    (`VLLM_ML5_MTP_DRAFT_LMHEAD_BITS=2`, `VLLM_ML5_MTP_DRAFT_LMHEAD_MAX_M=2`, falling back to
    Marlin NVFP4 above `M=2`; zero target perplexity impact).
  - `0116`: `VLLM_ML5_GDP_B12X_PREFILL=1` SM121 CuTe-DSL GDP prefill (+ widened
    `gdn_decode_prep`, tested and left off).
- **Config / serving tuning (`deploy/serve-fast.sh`):** `--moe-backend b12x`,
  `--max-num-batched-tokens 16384`, `--kv-cache-memory-bytes 16 GiB` (`1,986,401` KV tokens,
  `1.89x` at 1M, leaving `24–26 GiB` free RAM per Spark), `rejection_sample_method: "block"` +
  `draft_sample_method: "probabilistic"` (exact same target distribution), plus
  `VLLM_ML5_SPARSE_MQA_WARMUP=1`, `VLLM_ML5_SKIP_PLAIN_CHAT_GRAMMAR=1`,
  `NCCL_PROTO=^LL128`, `NCCL_BUFFSIZE=2097152`, `OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`,
  `CUDA_DEVICE_MAX_CONNECTIONS=32`.

## Isolated ablations (on `spark-m5f:ring-s8`)

| Candidate | 1u (`t=0`) | 4u (`t=0`) | 16u (`t=0`) | 120K Prefill | 120K Decode | Quick NLL | Keep? |
|---|---:|---:|---:|---:|---:|---:|---|
| `s8-base` (`ring-s7` flags) | 50.7 | 116.0 | 239.3 | 2,316 (51.9 s) | 64.4 | +0.00802 | Baseline |
| `s8-bf12-head` (`0111`) | **52.3** | 114.8 | **244.2** | 2,316 (51.9 s) | **69.0** | **+0.00802** | **Yes** |
| `s8-cudnn-pf` (`0113`, `M>=512`) | 50.8 | 120.6 | 242.3 | 2,307 (52.1 s) | 66.2 | +0.00802 | No |
| `s8-gdp-b12x` (`0116` prefill + prep) | 49.9 | 118.5 | 240.3 | **2,457** (48.9 s) | 65.7 | **+0.00686** | **Prefill yes**, prep no |
| `s8-b12x-moe` (`--moe-backend b12x`) | 50.4 | **120.2** | **242.9** | **2,544** (47.2 s) | 64.6 | +0.00845 | **Yes** (overrides `cb71676c` result) |

RoCE ring probe (`deploy/probe.sh --numerics --benchmark`): `pipe_bytes=24 MiB` was slower
than NCCL at 23 MiB (`2,165` vs `1,565 µs`) and slower at 11–45 KiB (`24.1` / `36.7` vs
`18.3` / `23.4 µs`), so `pipe_bytes=0` stays.

## Stacked & config sweep (both `temp=0` and `temp=1.0`)

| Candidate | 1u / 4u / 16u (`t=0`) | 1u / 4u / 16u (`t=1.0`) | 120K Prefill | 120K Decode | Notes |
|---|---|---|---|---:|---|
| `ring-s7` / `ring-s4` baseline | 51.5 / 119 / 242 | 44.6 / 110.9 / 221.0 | 2,319 | 64.4 | Previous best |
| `s8-stack1` (`b12x` MoE + GDP prefill + BF12 head, 8K) | 51.2 / 121.1 / 245.3 | 46.9 / 109.0 / 228.3 | 2,689 | 66.7 | Beats Hyperflare prefill (2,681) |
| `s8-stack1-16k` (+ 16K chunk, 16 GiB KV, NCCL/host env) | 50.9 / 121.7 / **248.8** | — | 2,747 | 66.6 | +18.5% prefill |
| `s8-stack1-block` / `s8-champ-v1` (+ `block`/`probabilistic`) | 51.7 / 121.6 / 243.6 | **52.5 / 120.5 / 235.1** | 2,740–2,746 | 65.9–66.5 | Huge `t=1.0` jump (+18% 1u) |
| `s8-champ-d3-block-mtp3` (`MTP=3`) | 49.7 / 115.6 / 233.2 | 48.8 / 112.9 / 224.5 | 2,725 | 75.7 | `MTP=2` still beats `MTP=3` |
| `s8-champ-v2-24k` (`24576` chunk, `MAX_SEQS=24`) | 50.8 / 117.8 / 241.6 | OOM-killed | 2,510 | 68.0 | Past L2/memory cliff; dropped |
| **`s8-champ-v2`** (`s8-champ-v1` + hybrid 2-bit/NVFP4 draft head + shared-expert overlap) | **53.6 / 121.9 / 247.7** | **50.2 / 119.5 / 237.9** | **2,753** (43.6 s) | **68.8** | **Deployed via `deploy/serve-fast.sh`** |

## Accuracy gate (`tools/gate` vs BF16 `ring-det` reference)

Full gate on `s8-champ-v1` (identical target weights, kernels, and distribution to `s8-champ-v2`) plus direct live confirmation on `s8-champ-v2`:
- **Prefill-path perplexity (400 prompts, 92,387 positions, serial):** `+0.488%` `[+0.423%, +0.554%]` on live `s8-champ-v2` (`+0.523%` `[+0.460%, +0.587%]` on `s8-champ-v1`; **PASS**, threshold `+1.00%`).
- **Decode-path perplexity (400 prompts, 19,600 positions, serial):** `+0.253%` `[+0.185%, +0.319%]` (**PASS**, lower than `ring-s7`'s `+0.27%`).
- **Tool calls (130 cases):** `128 / 130`, `0` malformed (`net +0`, `p = 1.000`, **PASS**).
- **Coding tasks (120 tasks, Docker sandbox):** `119 / 120` (`99.2%`, `c044` only, `net -0.83 pts`, `p = 1.000`, reply tokens `-5.2%`, **PASS**).
- **Long-context needle retrieval:** `5 / 5` at 120K (`2,746–2,753 tok/s`) and `5 / 5` at 500K (`500,792` tokens, `1,607 tok/s` prefill, `60.7 tok/s` decode, `23–25 GiB` RAM free per Spark).
