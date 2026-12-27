# nemochonk-flash-4x-dgx-spark

Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, 422B total / 24B active) on four
NVIDIA DGX Sparks.

**Status (2026-12-27): it runs, with the full 1M-token context, on four Sparks cabled in a
ring with no switch, or through a switch.**

| Version | GPU clock | 1 user | 4 users | 16 users | Prefill at 120K | Perplexity change |
|---|---|---|---|---|---|---|
| Mistral's weights as shipped, 3 draft tokens (before the host update below) | capped | 25.0 | 73.6 | 181 | | reference |
| Full precision, tuned (2 draft tokens, quantised draft head, ring RDMA all-reduce, fused linear-attention decode) | capped | 35.3 | 98.0 | 216 | 2,132 | not lossy |
| `s7`: trunk, linear attention and latent projections in MXFP8, up-projection split across the Sparks | capped | 51.5 | 119 | 242 | 2,319 | +0.46% / +0.27% |
| `s8`: + `b12x 84fa0d61` W4A8 MoE & CuTe-DSL GDP prefill, lossless BF12 `lm_head`, shared-expert overlap, 16K chunks, `block`/`probabilistic` MTP-2 | capped | 53.6 | 122 | 248 | 2,753 | +0.49% / +0.25% |
| `s8` through a switch | uncapped | 54 to 56 | 116 to 129 | 237 to 247 | 2,826 | same weights / +0.26% |
| **`s10`: + 6-bit copies of the dense layers for decoding, two-stage `lm_head`, through a switch (the default)** | uncapped | **66** | **133 to 139** | **249 to 255** | **2,827** | **+0.48% / +0.25%** |

All at temperature 0. "Capped" is a 2,200 MHz limit on the GPU clock that these Sparks ran with
for cooling; uncapped they hold 2,400 to 2,500 MHz under load. The cap came off and the switch
went in between the two `s8` rows, so their difference is not the clock alone. Ranges are over
repeated runs; the 120K figures are single runs. `s10` has not been measured on a ring.

Tokens a second in total; prefill in tokens a second. The perplexity change is against the
full-precision reference, on the prefill path and on the decode path, each with a 95%
interval inside +1%. Tool calling (128 of 130 cases against 128 on `s8`) and coding (119–120 of 120
tasks, run in a sandbox) show no significant change. Retrieval of five facts is 5 of 5 from 8K to 1M tokens. Start to ready takes about
230–240 s (260–285 s on `s10`). Every row but the first was measured with kernel 7.0.0-1027 and driver 580.196.07; that
host update added 4 to 6% by itself.

Every lossy step is scored by the accuracy gate in `tools/gate` before it is kept. Settings
that failed it, or gained nothing, are written up too: 4-bit dense layers, 8-bit expert
activations, a shared output head and a third draft token. See
[6-bit decode copies](docs/research/2026-12-27-integer-decode-copies.md),
[s8 optimizations](docs/research/2026-12-21-s8-optimizations.md),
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

## Using a switch

The scripts start in ring mode, for four Sparks cabled to each other with no switch: each Spark
talks to its two neighbours only. With a switch every Spark reaches every other, so use the direct
mode. Give the devices and the address index of your own switch ports:

```bash
export EXTRA_ENV="-e VLLM_ALLREDUCE_B12X_ROCE_RING=0 -e NCCL_IB_SUBNET_AWARE_ROUTING=0 \
  -e NCCL_IB_HCA==rocep1s0f1,roceP2p1s0f1 -e B12X_ROCE_HCA=rocep1s0f1,roceP2p1s0f1 \
  -e NCCL_IB_GID_INDEX=3 -e B12X_ROCE_GID_INDEX=3"
deploy/serve-fast.sh start
```

- The devices are the two RoCE devices of the port that goes to the switch (`ibv_devices`).
- The index is that port's RoCE v2 entry for its IPv4 address (`show_gids`). It must be the same
  on all four Sparks.
- If the switch gives RDMA traffic its own lossless class, also set `NCCL_IB_TC` and
  `B12X_ROCE_TRAFFIC_CLASS` to the value it expects.

Image tags were called `ring-s7`, `ring-s8` and so on before 2026-12-27. They are now `s7`, `s8`
and `s10`, and the base image is `spark-m5f:base`: every one of them runs on a ring or a switch.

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
