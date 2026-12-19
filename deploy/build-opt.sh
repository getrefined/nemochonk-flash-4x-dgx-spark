#!/bin/bash
# Build an optimisation image on every node: the serving image plus the named patches from image/opt.
#   deploy/build-opt.sh "0005" spark-m5f:ring-0005
# Then start it with IMAGE=spark-m5f:ring-0005 deploy/serve.sh start.
# B12X=cb71676c also swaps in the vendored b12x package (image/flashinfer), which 0006 and 0011 need:
#   B12X=cb71676c deploy/build-opt.sh "0102 0005 0011 0103" spark-m5f:ring-roce
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/lib.sh"
PATCHES=${1:?patch numbers, e.g. "0005 0008"}; TAG=${2:?image tag}
ROOT=$(dirname "$HERE")
for ((r = 0; r < N; r++)); do
  ( tar -C "$ROOT/image" -c Dockerfile.opt opt flashinfer | ssh -o BatchMode=yes "${NODE_SSH[$r]}" \
      "rm -rf $STATE_DIR/build-opt && mkdir -p $STATE_DIR/build-opt && tar -C $STATE_DIR/build-opt -x && \
       docker build -q -f $STATE_DIR/build-opt/Dockerfile.opt --build-arg BASE=$BASE_IMAGE --build-arg PATCHES='$PATCHES' --build-arg B12X=${B12X:-} \
         -t $TAG $STATE_DIR/build-opt 2>&1 | tail -3" | sed "s/^/rank $r: /" ) &
done
wait
