# Ring qualification, stage 1 (2026-12-18)

First result measured on the hardware. Four DGX Sparks cabled in a ring, no switch; each cable
carries two RoCE devices (one per PCIe root), each with its own IPv4 /24. No model weights
were loaded.

## Method

`deploy/probe.sh --numerics --benchmark` runs `tools/probe_collectives.py` in the serving image
(`spark-m5f:ring`) on all four nodes at once. It builds vLLM's own tensor-parallel groups and
checks all-reduce, all-gather, reduce-scatter and broadcast from every root, eagerly and in
replayed CUDA graphs, BF16 and FP32, seven sizes from 16 bytes to 8 MiB, with rank-coded
inputs and exact comparison.

Control plane (rendezvous, Gloo, NCCL bootstrap) on the management LAN; data on the ring.
NCCL 2.32.3 rebuilt with `image/nccl/`, `NCCL_ALGO=Ring`, `NCCL_RUNTIME_CONNECT=1`,
`NCCL_CUMEM_ENABLE=1`, subnet-aware routing with a /24 prefix, PAT, NVLS, CollNet, MNNVL, RMA
and GIN off. Full list: `ring_env` in `deploy/lib.sh`.

## Result

Every run passed on all four ranks: 14 exact checks each, the four ranks agree bit for bit on
every all-reduce result, no RDMA error counter moved, and the hosts' forwarded-datagram
counters did not change, so nothing went through a neighbour. The library loaded was the
rebuilt one (its hash differs from the wheel's). Each rank's rings read previous, self, next.

With cancellation-sensitive inputs the result differs from a rank-order FP32 sum by at most
0.75 against the float64 sum, on values near 2^27: the ring adds in a different order. That
is reduction order, not corruption, and it means TP=4 on a ring is not bit-identical to
another topology.

All-reduce latency inside a replayed CUDA graph, BF16, microseconds per call (slowest rank
per sample, median of five samples; one run per row, so differences of 10% are within what a
rerun might move):

| Profile | Channels | 11 KB (one token) | 45 KB | 180 KB | 2.9 MB | 23 MB |
|---|---|---|---|---|---|---|
| merged devices | 4 | 79 | 100 | 131 | 391 | 1590 |
| graph file, merging off | 2 | 96 | 103 | 148 | 430 | 1670 |
| graph file, merging off | 4 | 87 | 102 | 138 | 411 | 2333 |
| graph file, merging off, both directions (mode 2) | 4 | 76 | 95 | 124 | 386 | 2463 |
| graph file, merging off | 8 | 64 | 84 | 171 | 575 | 3822 |

## Reading

- **The merged profile works on this cabling.** NCCL merges a card's two ports into one
  device, and here those ports go to different neighbours, so we expected half the traffic to
  be forwarded through a neighbour. It is not. This is the profile `sparknet` renders for a
  ring and it needs no graph file, so it is the default (`PROFILE=merged`).
- A one-token all-reduce costs 64 to 96 microseconds whichever profile is used. The model has
  92 sublayers, so communication is of the order of 10 ms per decode step before any other
  work. That is the size of the prize for a one-shot all-reduce later.
- Eight channels help the smallest message and hurt everything above 100 KB. Not adopted.

## Two things that had to be fixed to get here

- Docker's default 64 MB `/dev/shm` is too small for NCCL (`--shm-size 4g`, or `--ipc host`).
- `ssh` between the Sparks is only set up from the first node, so images and weights are
  distributed from there.

## First boot, stage 2 (same day)

`deploy/serve.sh` with its defaults: reference path, 128K context, 8 GiB KV cache, four
sequences, merged NCCL profile with four channels.

- Ready 219 s after start. Weights load in 100 to 120 s per rank from local NVMe, 60.75 GiB
  per Spark; about 40 GiB stays free.
- Expert kernel: Humming, "indexed gemm". Sparse-attention top-k backend: "persistent".
- One user, 700 generated tokens, temperature 0, streamed, two runs: 0.19 to 0.24 s to first
  token, 17.6 and 17.7 tokens/s. No draft model, so this is also steps per second.
- A first sanity prompt (arithmetic and a capital city) was answered correctly, with reasoning.
- Rank 0's chip reached 81 C under this light load with the thread-pinning script not yet run.

Not yet done: quality baseline, vision, tool calls, long context, concurrency, speculative
decoding.
