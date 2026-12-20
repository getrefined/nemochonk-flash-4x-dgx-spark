# Hyperflare benchmark on the ring

2026-12-20. One community-prepared Hyperflare ("Flare") package for this model, run on the
four Sparks over the ring and measured with the same scripts as the vLLM stack. Host
software: kernel 7.0.0-1027, driver 580.196.07.

## What was run

- Runtime: Flare 0.7.7, the arm64 release binary, digest checked against the release page.
  Its authors call it a research prototype.
- Package: `rickybrent/NemoChonk-Flash-422B-A24B-Preview-HYPERFLARE-TP4-gb10`, branch `gb10`,
  commit `26ca0748`, build `gb10-tp4-202612200240`. Each Spark holds its own rank only
  (63 GiB). Every file was checked against the package's hashes after download.
- Precision of the package: MXFP4 experts with 8-bit activations, FP8 key/value cache,
  MXFP8 linear-attention projections, MXFP8 draft head, lossless 12-bit output head.
- Sampling is fixed by the package at temperature 1.0, top-p 1, min-p 0.005. A request for
  temperature 0 is clamped.
- Launcher: `deploy/flare.sh`. One container per Spark, not root, the package mounted
  read-only, no home directory, no Flare agent or daemon installed. Ring flags
  `--roce-ring --roce-proxy`, three draft tokens with adaptive verification, 16 users.

A package holds compiled GPU kernels from its publisher. Starting it means accepting the
publisher's signing key, which lets those kernels run on the GPUs, and it records agreement
to the model licence. Compare the key fingerprint with the package card before the first
start.

## Speed

Tokens a second, our prompts, both engines at temperature 1.0 (vLLM with min-p 0.005 and
fixed seeds, to match the package's fixed sampling).

| | 1 user | 4 users | 16 users | Prefill at 30K | Prefill at 120K | Start-up |
|---|---|---|---|---|---|---|
| vLLM, image `ring-s4`, 8-bit trunk, linear attention and latent | 44.6 | 110.9 | 221.0 | not taken | 2,319 | about 230 s |
| Hyperflare package | 42.6 | 97.6 | 218.0 | 2,831 | 2,681 | 22 s |
| Difference | −4% | −12% | −1% | | +16% | |

- A one-user repeat on Hyperflare gave 41.4.
- Time to first token on Hyperflare: 0.11 s for one user, 1.41 s median at sixteen.
- Both prefill runs found 5 of 5 facts.
- Hyperflare loads 62.2 GiB of weights per rank in 6.5 s and leaves 14 to 15 GiB free on
  each Spark.
- For scale, the same vLLM stack at temperature 0 gives 50.1 / 117.4 / 243.0. Sampling at
  temperature 1.0 lowers draft acceptance (about 2.0 accepted per step).

## Task checks

| Check | Hyperflare | Reference |
|---|---|---|
| Tool cases | 128 of 130, none malformed | 128 of 130 (the same two failures) |
| Coding tasks (run in the sandbox) | 120 of 120 | 120 of 120 |
| Reply length | +1.2% [−8.3, +14.8] | |

## Not measured

Perplexity against our BF16 reference. The package has no prompt scoring and clamps
temperature 0, so neither path of the gate can run. Its 8-bit expert activations and FP8
cache are therefore unmeasured against the 1% rule. The task checks above only catch a loss
of several points.

## Reading

- **Decode is level or behind.** Both engines use the same expert and linear-attention
  kernels (the b12x fork), so the remaining differences are scheduling and draft policy.
- **Prefill is 16% faster at 120K**, and start-up is ten times faster. Those are the two
  things to learn from.
- **On a ring it runs one relay path** ("2 rails per neighbor, experimental CPU relay
  ring"). A switch may change the sixteen-user figure.
- Not a faster way to serve this model on this cluster today.

## First start

The first start failed with "rank 1 selected different prefix pool settings". Every rank
must get the same serving options, not rank 0 only. `deploy/flare.sh` passes them to all.
