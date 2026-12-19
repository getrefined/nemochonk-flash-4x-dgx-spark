# Vendored b12x

`b12x-cb71676c.tar.gz` is the `b12x` package of `local-inference-lab/flashinfer` at commit
`cb71676c433358f8b91d6ca1a12a052e9c7a73c1` (2026-12-17), copied here unchanged so that an image
build downloads nothing. `SHA256SUMS` pins it; `image/Dockerfile.opt` checks the sum and installs
it when built with `B12X=cb71676c`.

b12x is FlashInfer's set of kernels for SM120 and SM121 GPUs. The serving image already carries
the b12x of FlashInfer 0.7.7. This copy is newer and is needed for two things that release lacks:

- the model's clamped ReLU² activation in the b12x expert kernel (`image/opt/0006`);
- the RDMA all-reduce that `image/opt/0011` drives, including its neighbour-ring mode
  (`ring=True`), which `image/opt/0103` switches on.

## What is in the archive

| Path in the archive | From the fork |
|---|---|
| `flashinfer/experimental/b12x/` | the same path, without `_compat/` |
| `b12x/` | `flashinfer/experimental/b12x/_compat/b12x/` (the import shim; identical to 0.7.7's) |
| `_flashinfer_device_constants.py`, `_flashinfer_filelock.py` | repository root |
| `b12x-licences/` | `LICENSE`, `NOTICE`, `LICENSE.kda-for-kda.txt`, `licenses/` |

This is the same selection the starting recipe installs
(`willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM`, revision `179060d3`), which downloads it at
build time instead. To rebuild the archive from the fork's source tarball, lay the files out as
above and pack them with `tar --sort=name --owner=0 --group=0 --numeric-owner
--mtime='2026-12-17 00:00:00Z' -c . | gzip -n -9`.

Licence: Apache-2.0, with BSD-3-Clause and MIT parts as its `NOTICE` lists. The licence files
travel in the archive and are installed to `/opt/spark-m5f/b12x-licences`.

## Where the fork stands

It left upstream `flashinfer-ai/flashinfer` on 2026-11-07, just after v0.7.5, and is 639 commits
ahead at this revision; upstream has moved on by about 1,000 commits of its own. The kernels in
FlashInfer 0.7.7 name `lukealonso/b12x` and `local-inference-lab/b12x` as their source, and the
same author wrote 263 of the fork's 639 commits, so this is where b12x is developed, not a
stranger's copy of it. 371 of the 526 files that 0.7.7 ships differ here and 340 are new.

## What was read, 2026-12-19

29 MB of Python and C was not read line by line. The check was for what the code can do besides
compute:

- **Network:** none. `socket` appears twice, for an interface-netmask ioctl and in the
  checkpoint loader; there is no HTTP, no download, no listening socket.
- **Other programs:** a C compiler, to build `comm/roce/_roce_proxy.c` (and the checkpoint
  loaders, which this project does not use) into a cache directory on first use; `pkg-config`;
  `lldpctl`, if present, to find which ports share a cable. 0.7.7 does the first two already.
- **The RDMA proxy** (`_roce_proxy.c`, 2,561 lines): libibverbs and pthreads only. It opens the
  RDMA devices, registers memory and posts writes; it opens no socket and starts no program.
  Its one file read is `/sys/devices/system/cpu/cpu*/cpu_capacity`.
- **Dynamic code:** no `eval`, `exec`, base64 or compressed payloads. `pickle` passes compile
  jobs between its own worker processes.
- **File writes:** compiled kernels and the proxy library under the cache directory; export and
  tuning tools that nothing here calls.

Its own README calls the ring mode experimental: "Full-model ring serving and ring performance
under a model remain unqualified." Qualifying it on this ring is this project's job
(`deploy/probe.sh` with an image built from it).
