# spark-m5f

Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, 422B total / 24B active) on four
NVIDIA DGX Sparks.

**Status (2026-12-19): it runs, with the full 1M-token context.** The model serves from four
Sparks cabled in a ring. With the 3-token draft model and a quantised draft head, which do not
change what the model outputs, one user gets 28 tokens/s and sixteen users 191 tokens/s in
total; start to ready takes 220 s. Converting the BF16 trunk and linear attention to MXFP8
reaches 34.5 tokens/s for one user at a measured cost of about 0.9% in perplexity. Retrieval
of five facts is 5 of 5 from 8K to 1M tokens. Task-level accuracy is not yet measured. See
[speed patches](docs/research/2026-12-19-speed-patches.md),
[long context and repeatability](docs/research/2026-12-19-context-and-repeatability.md) and
[ring qualification](docs/research/2026-12-18-ring-qualification.md).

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
