# nemochonk-flash-4x-dgx-spark

Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, 422B total / 24B active) on four
NVIDIA DGX Sparks.

**Status (2026-12-27): it runs, with the full 1M-token context, on four Sparks cabled in a
ring with no switch, or through a switch.**

| Setting | 1 user | 4 users | 16 users | Prefill at 120K | Perplexity change |
|---|---|---|---|---|---|
| Mistral's weights as shipped, 3 draft tokens (before the host update below) | 25.0 | 73.6 | 181 | | reference |
| Full precision, tuned (2 draft tokens, quantised draft head, ring RDMA all-reduce, fused linear-attention decode) | 35.3 | 98.0 | 216 | 2,132 | not lossy |
| Trunk, linear attention and latent projections in MXFP8, up-projection split across the Sparks (`ring-s7`) | 51.5 | 119 | 242 | 2,319 | +0.46% / +0.27% |
| + `b12x 84fa0d61` W4A8 MoE & CuTe-DSL GDP prefill, lossless BF12 `lm_head`, shared-expert overlap, 16K chunks, `block`/`probabilistic` MTP-2 (`ring-s8`) | 53.6 | 122 | 248 | 2,753 | +0.49% / +0.25% |

On four Sparks through a 200G switch (ranges over temperature 0 and 1):

| Setting | 1 user | 4 users | 16 users | Perplexity change |
|---|---|---|---|---|
| `ring-s8` | 54 to 58 | 122 to 133 | 236 to 247 | +0.49% / +0.26% |
| + 6-bit copies of the dense layers for decoding, two-stage `lm_head` (`ring-s10`, the default) | 64 to 66 | 133 to 144 | 243 to 252 | +0.48% / +0.25% |

Tokens a second in total; prefill in tokens a second. The perplexity change is against the
full-precision reference, on the prefill path and on the decode path, each with a 95%
interval inside +1%. Tool calling (128 of 130 cases against 128 on `ring-s8`) and coding (119–120 of 120
tasks, run in a sandbox) show no significant change. Retrieval of five facts is 5 of 5 from 8K to 1M tokens. Start to ready takes about
230–240 s (260–285 s on `ring-s10`). The last three rows of the first table were measured with kernel 7.0.0-1027 and driver 580.196.07; that
host update added 4 to 6% by itself.

Every lossy step is scored by the accuracy gate in `tools/gate` before it is kept. Settings
that failed it, or gained nothing, are written up too: 4-bit dense layers, 8-bit expert
activations, a shared output head and a third draft token. See
[6-bit decode copies](docs/research/2026-12-27-integer-decode-copies.md),
[ring-s8 optimizations](docs/research/2026-12-21-ring-s8-optimizations.md),
[sharding and 4-bit](docs/research/2026-12-20-sharding-and-4bit.md),
[the first gated queue](docs/research/2026-12-19-first-gated-queue.md),
[speed patches](docs/research/2026-12-19-speed-patches.md),
[long context and repeatability](docs/research/2026-12-19-context-and-repeatability.md),
[ring qualification](docs/research/2026-12-18-ring-qualification.md) and a
[Hyperflare comparison](docs/research/2026-12-20-hyperflare-benchmark.md).

Mistral's reference engine, a vLLM fork, supports datacenter Blackwell (SM100/SM103) and Hopper
(SM90). A DGX Spark's GB10 is SM121 and is not on that list. This repo is the work to close
that gap and to run the model tensor-parallel across four Sparks cabled in a ring.

## Start here

- [Engine survey](docs/research/2026-12-18-engine-survey.md): what the model is, what the
  reference engine does on a GB10, the routes considered and why.
- [Design](docs/specs/2026-12-18-design.md): the staged plan.

## Layout

- `docs/research/`: findings, each claim marked with its source.
- `docs/specs/`: designs.
- `image/`: the serving image (official vLLM nightly, compatibility patches, rebuilt NCCL);
  `image/opt/` holds the optional speed patches, each measured separately.
- `deploy/`: ring test, start / stop / status, cooling; a site file describes the cabling.
- `tools/gate/`: the accuracy gate. Perplexity against a reference on the prefill and decode
  paths with bootstrap intervals, 130 tool-call cases and 120 coding tasks. All prompts and
  tasks were written for this repo.
- `tools/probe_collectives.py`: weight-free test of the ring.
- `tools/needle.py`: long-context retrieval check.
- `tools/tensor_inventory.py`: lists a checkpoint's tensors from its safetensors headers,
  without downloading the weights.
- `data/`: the model's `params.json` and tensor inventory at the pinned revision.

## The short version

- The model fits easily: 240.5 GiB, about 60 GiB per Spark at tensor-parallel 4.
- The reference engine fails on a GB10 at one point, the choice of expert kernel. The kernel
  it uses on Hopper already has an SM120+ path.
- Speed at low concurrency is set by the BF16 trunk, which is 10% of the file but 79% of the
  bytes read per token.

## Credits and licence

Apache-2.0 (`LICENSE`). This repo holds no weights; the model is under Mistral's licence.

It stands on other people's work, listed in `NOTICE`: the four-Spark vLLM recipe by
`willyb23`, patches from `ericlewis/spark-nemochonk`, the NCCL ring patches from
`christopherowen/spark-ds41f`, the b12x kernels from `local-inference-lab/flashinfer`, and
pull requests to vLLM and to Mistral's fork. What is ours: the ring and repeatability fixes
(0101 to 0103), the latent-projection patches (0106, 0107), two fixes for 4-bit dense layers
(0108, 0109), the two-stage head and the integer decode copies (0117, 0118), the accuracy gate and the measurements.
