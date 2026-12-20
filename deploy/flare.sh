#!/bin/bash
# Serve a prepared Hyperflare ("Flare") core across the four Sparks, for comparison with the vLLM stack.
# One rank per Spark, started by hand in rank order of the ring (no Flare agents, no Orbit), each in a
# container that sees the GPU, the RDMA devices, the core (read-only) and a small state directory.
#   deploy/flare.sh            start      deploy/flare.sh stop      deploy/flare.sh status
#   deploy/flare.sh doctor     Flare's host preflight on every node
# Before the first start, on every node:
#   $FLARE_BIN_DIR/flare       the release binary (linux arm64), digest checked against the release page
#   $FLARE_CORE_DIR            the core as published: model.safetensors, publisher.json, and this rank's
#                              deployments/*/rank-R and weights/*/rank-R directories
# Settings (environment): FLARE_KEY and FLARE_PUBLISHER (the signing key fingerprint and publisher
#   namespace to accept; compare both with the core's card first), FLARE_MTP (3), FLARE_USERS (16),
#   FLARE_ARGS (more `flare run` arguments for rank 0), MIN_FREE_GIB (3).
# A core holds compiled GPU kernels from its publisher. Accepting the key lets them run on the GPUs.
# The API key is read on rank 0 from $STATE_DIR/api.env, as for deploy/serve.sh.
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/lib.sh"
NAME=flare; MIN_FREE_GIB=${MIN_FREE_GIB:-3}; RDV_PORT=${RDV_PORT:-29800}
FLARE_BIN_DIR=${FLARE_BIN_DIR:-$STATE_DIR/flare}; FLARE_CORE_DIR=${FLARE_CORE_DIR:-$(dirname "$MODEL_DIR")/hyperflare-m5f}
FLARE_STATE=$STATE_DIR/flare-state
RUN="docker run --user \$(id -u):\$(id -g) -e HOME=/state --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK \
  --ulimit memlock=-1 --ulimit nofile=1048576:1048576 --stop-timeout 60 \
  -v $FLARE_BIN_DIR:/flare:ro -v $FLARE_CORE_DIR:/core:ro -v $FLARE_STATE:/state --entrypoint /flare/flare"
case "${1:-start}" in
  stop) for ((r = 0; r < N; r++)); do on "$r" "kill \$(cat $STATE_DIR/flare-guard.pid 2>/dev/null) 2>/dev/null; docker stop -t 60 $NAME >/dev/null 2>&1; docker rm -f $NAME >/dev/null 2>&1; echo \"rank $r stopped\"" & done; wait; exit 0 ;;
  status)
    for ((r = 0; r < N; r++)); do
      on "$r" "echo \"rank $r: \$(docker inspect -f '{{.State.Status}}' $NAME 2>/dev/null || echo absent), \$(awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo) GiB free, \$(tail -1 $STATE_DIR/flare-guard.log 2>/dev/null)\""
    done
    curl -s -m 5 -o /dev/null -w "health: %{http_code}\n" "http://${NODE_CONTROL_IP[0]}:$API_PORT/health"; exit 0 ;;
  doctor) for ((r = 0; r < N; r++)); do echo "== rank $r"; on "$r" "mkdir -p $FLARE_STATE; $RUN --rm $BASE_IMAGE doctor 2>&1 | grep -E 'PASS|FAIL|WARN|status' -A6 | cut -c1-200"; done; exit 0 ;;
  start) ;;
  *) echo "usage: flare.sh [start|stop|status|doctor]"; exit 2 ;;
esac
: "${FLARE_KEY:?set FLARE_KEY to the signing key fingerprint from the card of the core}" "${FLARE_PUBLISHER:?set FLARE_PUBLISHER to the publisher namespace}"
TRUST="--publisher-keys /core/publisher.json --trust-store /state/trust.toml --dangerously-approve-key $FLARE_KEY --dangerously-accept-publisher $FLARE_PUBLISHER"
for r in 0 1 2 3; do
  # Every rank gets the same serving options: ranks that differ are refused at the rendezvous.
  ARGS="run /core/model.safetensors --rank $r --rendezvous ${NODE_CONTROL_IP[0]}:$RDV_PORT --prestaged $TRUST \
    --roce-ring --roce-proxy --max-concurrency ${FLARE_USERS:-16} --mtp-draft-tokens ${FLARE_MTP:-3} --mtp-adaptive-verification ${FLARE_ALL_ARGS:-}"
  [ "$r" != 0 ] || ARGS+=" \
    --host ${NODE_CONTROL_IP[0]} --port $API_PORT --no-advertise --served-model-name mistral-5-flash --api-key-file /state/api-key ${FLARE_ARGS:-}"
  on "$r" "set -e; [ -f $FLARE_CORE_DIR/model.safetensors ] || { echo 'rank $r: no core at $FLARE_CORE_DIR'; exit 1; }
    docker rm -f $NAME >/dev/null 2>&1 || true; kill \$(cat $STATE_DIR/flare-guard.pid 2>/dev/null) 2>/dev/null || true; mkdir -p $FLARE_STATE $STATE_DIR/logs
    [ $r != 0 ] || { ( umask 077; cut -d= -f2- $STATE_DIR/api.env | tr -d '\n' > $FLARE_STATE/api-key ); }
    # The guard, as in serve.sh: CPU and GPU share one memory, and a Spark that runs out stops answering even ssh.
    cat > $STATE_DIR/flare-guard.sh <<'G'
#!/bin/bash
until [ \"\$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)\" = true ]; do sleep 1; done
while [ \"\$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)\" = true ]; do
  read -r _ kb _ < <(grep MemAvailable /proc/meminfo); read -r _ ck _ < <(grep '^Cached:' /proc/meminfo)
  if [ \"\$kb\" -lt $((MIN_FREE_GIB * 1048576)) ]; then docker kill $NAME; echo \"\$(date -u +%FT%TZ) stopped: only \$((kb / 1024)) MiB left\" >> $STATE_DIR/flare-guard.log; exit; fi
  echo \"\$(date -u +%T) avail \$((kb / 1024)) MiB cached \$((ck / 1024)) MiB\" >> $STATE_DIR/logs/flare-mem.log
  [ \"\$ck\" -lt $((8 * 1048576)) ] || docker run --rm --privileged --entrypoint sh $BASE_IMAGE -c 'echo 1 > /proc/sys/vm/drop_caches' >/dev/null 2>&1
  sleep 1
done
G
    chmod +x $STATE_DIR/flare-guard.sh; : > $STATE_DIR/logs/flare-mem.log
    setsid nohup $STATE_DIR/flare-guard.sh >/dev/null 2>&1 < /dev/null &
    echo \$! > $STATE_DIR/flare-guard.pid
    $RUN -d --name $NAME $BASE_IMAGE $ARGS >/dev/null && echo 'rank $r started'" || { echo "rank $r failed to start"; exit 1; }
  [ "$r" != 0 ] || sleep 5   # rank zero opens the rendezvous port before the peers dial it
done
echo "follow: ssh ${NODE_SSH[0]} docker logs -f $NAME    ready: curl http://${NODE_CONTROL_IP[0]}:$API_PORT/health"
