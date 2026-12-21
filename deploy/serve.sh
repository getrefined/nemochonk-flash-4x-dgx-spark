#!/bin/bash
# Start Mistral 5 Flash across the four Sparks (ranks 3, 2, 1, then rank 0, which serves the API),
# with a memory guard on every node. Adapted from start-rank.sh in
# willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM (Apache-2.0) for a ring and for the
# reference path: Mistral's weights as shipped, BF16 trunk and head, no speculative decoding.
#   deploy/serve.sh            start      deploy/serve.sh stop      deploy/serve.sh status
# Settings (environment): MAX_MODEL_LEN (131072), KV_GIB (8), MAX_SEQS (4), MTP (0; N draft tokens),
#   MTP_HEAD (a quantisation for the drafter's copy of the output layer, e.g. nvfp4; needs image/opt 0005),
#   IMAGE (another image tag for this run), EXTRA_ENV ("-e K=V ..." for every rank), EXTRA_ARGS (more vllm serve arguments), PROFILE, CHANNELS.
# The API key is read on rank 0 from $STATE_DIR/api.env (mode 600, VLLM_API_KEY=...).
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/lib.sh"
NAME=m5f; MIN_FREE_GIB=${MIN_FREE_GIB:-10}
case "${1:-start}" in
  stop) for ((r = 0; r < N; r++)); do on "$r" "docker rm -f $NAME >/dev/null 2>&1; kill \$(cat $STATE_DIR/guard.pid 2>/dev/null) 2>/dev/null; echo \"rank $r stopped\"" & done; wait; exit 0 ;;
  status)
    for ((r = 0; r < N; r++)); do
      on "$r" "echo \"rank $r: \$(docker inspect -f '{{.State.Status}}' $NAME 2>/dev/null || echo absent), \$(awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo) GiB free, \$(tail -1 $STATE_DIR/guard.log 2>/dev/null)\""
    done
    curl -s -m 5 -o /dev/null -w "health: %{http_code}\n" "http://${NODE_CONTROL_IP[0]}:$API_PORT/health"; exit 0 ;;
  start) ;;
  *) echo "usage: serve.sh [start|stop|status]"; exit 2 ;;
esac
MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}; KV_GIB=${KV_GIB:-8}; MAX_SEQS=${MAX_SEQS:-4}; MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-8192}; MOE_BACKEND=${MOE_BACKEND:-humming}; MTP=${MTP:-0}
[ "$PROFILE" != graph ] || write_graphs
HEAD=""; [ -z "${MTP_HEAD:-}" ] || HEAD=",\"draft_lm_head_quantization\":\"$MTP_HEAD\""
SPEC_X=""; [ -z "${SPEC_EXTRA:-}" ] || SPEC_X=",$SPEC_EXTRA"
SPEC=""; [ "$MTP" = 0 ] || SPEC="--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP$HEAD$SPEC_X}'"
for r in 3 2 1 0; do
  API="--headless"; ENVF=""
  [ "$r" != 0 ] || { API="--host ${NODE_CONTROL_IP[0]} --port $API_PORT"; ENVF="--env-file $STATE_DIR/api.env"; }
  on "$r" "set -e; [ -f $MODEL_DIR/params.json ] || { echo 'rank $r: no checkpoint at $MODEL_DIR'; exit 1; }
    docker rm -f $NAME >/dev/null 2>&1 || true; kill \$(cat $STATE_DIR/guard.pid 2>/dev/null) 2>/dev/null || true; mkdir -p $STATE_DIR/cache $STATE_DIR/logs
    # The guard: CPU and GPU share one memory here, and a Spark that runs out stops answering even ssh.
    # While the engine loads it also evicts the page cache the loader fills; the engine is killed below $MIN_FREE_GIB GiB.
    cat > $STATE_DIR/m5f-guard.sh <<'G'
#!/bin/bash
until [ \"\$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)\" = true ]; do sleep 1; done; i=0
while :; do
  read -r _ kb _ < <(grep MemAvailable /proc/meminfo); read -r _ ck _ < <(grep '^Cached:' /proc/meminfo)
  if [ \"\$kb\" -lt $((MIN_FREE_GIB * 1048576)) ]; then docker kill $NAME; echo \"\$(date -u +%FT%TZ) stopped: only \$((kb / 1024)) MiB left\" >> $STATE_DIR/guard.log; exit; fi
  i=\$((i + 1))
  if [ \$((i % 10)) = 0 ]; then
    [ \"\$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)\" = true ] || exit
    echo \"\$(date -u +%T) avail \$((kb / 1048576)) GiB cached \$((ck / 1048576)) GiB\" >> $STATE_DIR/logs/mem.log
    [ \"\$ck\" -lt $((8 * 1048576)) ] || docker run --rm --privileged --entrypoint sh $IMAGE -c 'echo 1 > /proc/sys/vm/drop_caches' >/dev/null 2>&1
  fi
  sleep 1
done
G
    chmod +x $STATE_DIR/m5f-guard.sh; : > $STATE_DIR/logs/mem.log
    setsid nohup $STATE_DIR/m5f-guard.sh >/dev/null 2>&1 < /dev/null &
    echo \$! > $STATE_DIR/guard.pid
    docker run -d --name $NAME --gpus all --network host --ipc host --device /dev/infiniband --cap-add IPC_LOCK \
      --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=1048576:1048576 \
      -v $MODEL_DIR:/model:ro -v $STATE_DIR/cache:/cache $ENVF \
      -e HF_HUB_OFFLINE=1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
      -e XDG_CACHE_HOME=/cache -e HF_HOME=/cache/hf -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton \
      -e CUDA_CACHE_PATH=/cache/nv -e FLASHINFER_WORKSPACE_BASE=/cache/fi -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -e VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0 $(ring_env "$r") ${EXTRA_ENV:-} \
      $IMAGE /model --served-model-name mistral-5-flash \
      --tensor-parallel-size $N --nnodes $N --node-rank $r --master-addr ${NODE_CONTROL_IP[0]} --master-port $MASTER_PORT \
      --distributed-executor-backend mp --max-model-len $MAX_MODEL_LEN --kv-cache-memory-bytes $((KV_GIB * 1024 ** 3)) \
      --gpu-memory-utilization 0.80 --max-num-seqs $MAX_SEQS --max-num-batched-tokens $MAX_BATCHED_TOKENS \
      --tokenizer-mode mistral --config-format mistral --load-format mistral \
      --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice --moe-backend $MOE_BACKEND \
      $SPEC ${EXTRA_ARGS:-} $API >/dev/null && echo 'rank $r started'" || { echo "rank $r failed to start"; exit 1; }
done
echo "follow: ssh ${NODE_SSH[0]} docker logs -f $NAME    ready: curl http://${NODE_CONTROL_IP[0]}:$API_PORT/health"
