#!/bin/bash
# Stage 1: weight-free communication qualification on the ring (tools/probe_collectives.py),
# one container per node, started together. Nothing else may be using the GPUs' network links.
#   deploy/probe.sh [--numerics] [--benchmark]
#   PROFILE=graph|merged CHANNELS=1|2|4|8 NCCL_DEBUG=INFO deploy/probe.sh
#   IMAGE=<tag> EXTRA_ENV="-e K=V ..." deploy/probe.sh    another image, more environment for every rank
# Prints each rank's result line; exits non-zero unless all four passed. Logs: $STATE_DIR/logs/probe-rank<r>.log.
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/lib.sh"
TAG=${TAG:-$PROFILE-c$CHANNELS${NCCL_BIDIR:+-bidir$NCCL_BIDIR}}
[ "$PROFILE" != graph ] || write_graphs
pids=()
for ((r = 0; r < N; r++)); do
  scp -q "$HERE/../tools/probe_collectives.py" "${NODE_SSH[$r]}:$STATE_DIR/probe_collectives.py"
  on "$r" "mkdir -p $STATE_DIR/logs; docker rm -f m5f-probe >/dev/null 2>&1; timeout 600 docker run --rm --name m5f-probe \
    --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 --shm-size 4g --memory 16g \
    $(ring_env "$r") ${EXTRA_ENV:-} -v $STATE_DIR/probe_collectives.py:/probe.py:ro --entrypoint python3 $IMAGE \
    /probe.py --rank $r --world-size $N --master-addr ${NODE_CONTROL_IP[0]} --master-port $MASTER_PORT $* \
    > $STATE_DIR/logs/probe-rank$r-$TAG.log 2>&1" &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
for ((r = 0; r < N; r++)); do
  line=$(on "$r" "grep '\"passed\": true' $STATE_DIR/logs/probe-rank$r-$TAG.log | tail -1")
  if [ -n "$line" ]; then echo "$line"; else fail=1; echo "rank $r FAILED:"; on "$r" "tail -15 $STATE_DIR/logs/probe-rank$r-$TAG.log" | cut -c1-300; fi
done
exit $fail
