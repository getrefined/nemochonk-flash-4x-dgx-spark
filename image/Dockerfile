# Mistral 5 Flash on DGX Spark (GB10, sm_121): the serving image.
#
#   image/prepare-nccl.sh            # fetches NCCL at the pinned tag and applies image/nccl/series
#   docker build -t spark-m5f:ring image
#
# Stages:
#   compat  official vLLM nightly + the compatibility patches in image/patches (Python only).
#           Enough to boot the model on one fabric with the wheel's own NCCL.
#   ring    compat + NCCL 2.32.3 rebuilt with image/nccl (AArch64 send-path fix, opt-in ring balancing).
#
# The base is pinned by digest: patch 0001 is the diff of vLLM pull request 75326 against it.
# Once an official ARM64 nightly built after that pull request exists, move BASE and drop 0001.
ARG BASE=vllm/vllm-openai@sha256:1e677792c92d1d34b53a2c26da904c039db035924cb5e36e41a158128c0f2c46

FROM ${BASE} AS nccl-builder
USER root
COPY nccl-source /workspace/nccl
ARG NCCL_COMPILE_JOBS=8
RUN set -eux; \
    make -C /workspace/nccl -j${NCCL_COMPILE_JOBS} src.build CUDA_HOME=/usr/local/cuda \
      NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"; \
    mkdir -p /opt/nccl; cp -L /workspace/nccl/build/lib/libnccl.so.2 /opt/nccl/libnccl.so.2

FROM ${BASE} AS compat
USER root
COPY patches /tmp/patches
RUN set -eu; \
    S=$(python3 -c 'from pathlib import Path; import vllm; print(Path(vllm.__file__).parent.parent)'); \
    cd "$S"; \
    for p in /tmp/patches/*.patch; do echo "applying $p"; patch -p1 --fuzz=0 --no-backup-if-mismatch < "$p"; done; \
    rm -rf /tmp/patches; python3 -m compileall -q "$S/vllm/models/mistral"

FROM compat AS ring
COPY --from=nccl-builder /opt/nccl/libnccl.so.2 /opt/spark-m5f/libnccl.so.2
RUN set -eu; \
    test "$(python3 -c 'import importlib.metadata as m; print(m.version("nvidia-nccl-cu13"))')" = 2.32.3; \
    target=$(python3 -c 'from pathlib import Path; import nvidia.nccl; print(Path(nvidia.nccl.__path__[0]) / "lib/libnccl.so.2")'); \
    test -f "$target"; cp -p "$target" /opt/spark-m5f/libnccl.so.2.wheel; \
    install -m 0755 /opt/spark-m5f/libnccl.so.2 "$target"; \
    sha256sum "$target" /opt/spark-m5f/libnccl.so.2.wheel > /opt/spark-m5f/nccl.sha256
