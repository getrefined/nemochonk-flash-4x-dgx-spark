# NCCL patch series

Applied by `image/prepare-nccl.sh` to `NVIDIA/nccl` `v2.32.3-1` (`12df1a11`), the version the
base image ships as the `nvidia-nccl-cu13` wheel. The four patches come unchanged from
`christopherowen/spark-ds41f` (revision `759419e9`, Apache-2.0; candidate-83 series); the
patched tree is `bae6b6ad`, the one that project qualified on four Sparks.

- `0001` (Stanislav Bardyuk) orders two loads in the RoCE send path. On AArch64 they can be
  reordered, which hangs a proxy thread or posts too few writes. Upstream: NVIDIA/nccl#2393,
  fixing NVIDIA/nccl#1983.
- `0002` to `0004` (Christopher Owen) add opt-in channel balancing for switchless rings
  (`NCCL_SWITCHLESS_BIDIRECTIONAL`, `NCCL_MIN_TRAFFIC_PER_CHANNEL`). Unset, NCCL plans as
  upstream does.
