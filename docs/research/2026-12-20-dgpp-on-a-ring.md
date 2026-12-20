# DGPP on a ring: held for the switch

2026-12-20. `HawkBearPig/dgpp` at `42236d8` ships a four-rank template for this model and
reports 55.8 (prose) to 73.3 (JSON) tokens a second for one client and 183 to 259 for eight,
on four GB10 nodes with two RoCE rails. Those are its authors' figures, greedy, timed from
the second output token. Nothing here has been measured by us.

## Why it has not run

- DGPP opens an RDMA connection between every pair of ranks. Our four nodes are cabled as a
  ring, so two pairs have no direct link.
- Reaching them needs hardware forwarding on the middle nodes. That is a root change to the
  network on every node, it flaps the links, and it takes away the second rail.
- The owner chose to wait for the switch instead.

## What is ready

- The server builds from source on a GB10 node inside an Ubuntu 24.04 container (the host
  image lacks the OpenSSL headers). Release preset, video input off.
- Binary `dgpp-serve`, SHA-256
  `1f1d6f564292f7dc0f503ae92f6faad4e68a3ed4a39f706da4e66990fc78dbcc`. It has not been run.
- Template: `deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json`
  in the DGPP tree. It reads Mistral's consolidated checkpoint directly and wants 66 GiB of
  local disk per rank for its cache.

## Before the first run

- The API has no authentication and listens on every interface by default. Set
  `http.bind_host` to the address it should serve on.
- Commands: `scripts/dgpp-cluster doctor`, `up`, `status`, `down`, each with `--config`.
- The template keeps the trunk in BF16 for prefill and uses a lossless 12-bit form for
  decode, with 8-bit expert activations and an FP8 key/value cache, which its card says
  follow Mistral's reference. Our gate reference keeps expert activations in BF16, so score
  it with the gate before comparing speeds.
