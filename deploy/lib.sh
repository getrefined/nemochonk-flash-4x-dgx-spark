# Shared by deploy/*.sh: the site file and the NCCL environment for a ring.
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
SITE=${SITE:-$HERE/cluster.local.env}
[ -f "$SITE" ] || { echo "missing $SITE: copy deploy/cluster.example.env and edit it" >&2; exit 2; }
_IMAGE=${IMAGE:-}; _MODEL_DIR=${MODEL_DIR:-}
source "$SITE"
MODEL_DIR=${_MODEL_DIR:-$MODEL_DIR}   # MODEL_DIR in the environment serves another checkpoint
BASE_IMAGE=$IMAGE; IMAGE=${_IMAGE:-$IMAGE}   # IMAGE in the environment selects another tag for one run
N=${#NODE_SSH[@]}
[ "$N" = 4 ] || { echo "this ring profile is for four nodes" >&2; exit 2; }
CHANNELS=${CHANNELS:-4}
PROFILE=${PROFILE:-merged}  # graph: one NCCL device per port, channels pinned by a graph file
                            # merged: NCCL's merged devices, as sparknet renders for a ring

on() { local r=$1; shift; ssh -n -o BatchMode=yes "${NODE_SSH[$r]}" "$@"; }

# NCCL numbers devices in PCI order. With merging off each port is one device.
all_hcas() { echo "${NODE_PREV_HCAS[$1]},${NODE_NEXT_HCAS[$1]}" | tr ',' '\n' | sort -t p -k2 | paste -sd,; }

# An NCCL graph file for rank r: every ring channel listens on a device toward the previous
# rank, alternating over that cable's two devices. Subnet-aware routing then moves each send
# to the device on the next rank's subnet. Without it NCCL uses the same device index on
# every node, and on a ring cabled port-to-like-port that is the wrong cable for half the ranks.
graph_xml() {
  local r=$1 k idx ch="" all prev
  IFS=, read -r -a all <<<"$(on "$r" 'for d in /sys/class/infiniband/*; do echo "$(readlink -f $d/device) $(basename $d)"; done | sort | cut -d" " -f2 | paste -sd,')"
  IFS=, read -r -a prev <<<"${NODE_PREV_HCAS[$r]}"
  for ((k = 0; k < CHANNELS; k++)); do
    for idx in "${!all[@]}"; do [ "${all[$idx]}" = "${prev[$((k % ${#prev[@]}))]}" ] && break; done
    ch+="    <channel><net dev=\"$idx\"/><gpu dev=\"0\" rank=\"$r\"/><net dev=\"$idx\"/></channel>"$'\n'
  done
  echo '<graphs version="1">'
  for spec in "0 4" "1 3"; do   # ring, then tree (unused with NCCL_ALGO=Ring, kept on cables anyway)
    set -- $spec
    echo "  <graph id=\"$1\" pattern=\"$2\" crossnic=\"1\" nchannels=\"$CHANNELS\" speedintra=\"12\" speedinter=\"12\" latencyinter=\"0\" typeintra=\"LOC\" typeinter=\"P2C\" samechannels=\"1\">"
    printf '%s' "$ch"
    echo "  </graph>"
  done
  for spec in "4 6" "2 3" "3 5"; do
    set -- $spec
    echo "  <graph id=\"$1\" pattern=\"$2\" crossnic=\"0\" nchannels=\"0\" speedintra=\"0\" speedinter=\"0\" latencyinter=\"0\" typeintra=\"LOC\" typeinter=\"LOC\" samechannels=\"0\"/>"
  done
  echo '</graphs>'
}

write_graphs() {
  local r
  for ((r = 0; r < N; r++)); do
    graph_xml "$r" | ssh -o BatchMode=yes "${NODE_SSH[$r]}" "mkdir -p $STATE_DIR && cat > $STATE_DIR/nccl-graph.xml"
  done
}

# docker arguments carrying the ring's NCCL and control-plane environment for rank r
ring_env() {
  local r=$1 e
  e="-e VLLM_HOST_IP=${NODE_CONTROL_IP[$r]} -e GLOO_SOCKET_IFNAME=$CONTROL_IF -e NCCL_SOCKET_IFNAME==$CONTROL_IF"
  e+=" -e NCCL_NET=IB -e NCCL_NET_PLUGIN=none -e NCCL_IB_DISABLE=0 -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_ROCE_VERSION_NUM=2"
  e+=" -e NCCL_ALGO=Ring -e NCCL_RUNTIME_CONNECT=1 -e NCCL_CUMEM_ENABLE=1 -e NCCL_CUMEM_HOST_ENABLE=0"
  e+=" -e NCCL_PAT_ENABLE=0 -e NCCL_NVLS_ENABLE=0 -e NCCL_COLLNET_ENABLE=0 -e NCCL_MNNVL_ENABLE=0 -e NCCL_RMA_DISABLE=1 -e NCCL_GIN_ENABLE=0"
  e+=" -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1"
  e+=" -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_CROSS_NIC=1"
  e+=" -e NCCL_MIN_NCHANNELS=$CHANNELS -e NCCL_MAX_NCHANNELS=$CHANNELS"
  e+=" -e NCCL_IB_HCA==$(all_hcas "$r")"
  e+=" -e B12X_ROCE_HCA=$(all_hcas "$r")"   # the same devices for b12x's RDMA all-reduce, when an image has it
  case $PROFILE in
    graph) e+=" -e NCCL_IB_MERGE_NICS=0 -e NCCL_GRAPH_FILE=/nccl-graph.xml -v $STATE_DIR/nccl-graph.xml:/nccl-graph.xml:ro" ;;
    merged) e+=" -e NCCL_IB_MERGE_NICS=1" ;;
    *) echo "PROFILE is graph or merged" >&2; exit 2 ;;
  esac
  [ -z "${NCCL_BIDIR:-}" ] || e+=" -e NCCL_SWITCHLESS_BIDIRECTIONAL=$NCCL_BIDIR"
  [ -z "${NCCL_DEBUG:-}" ] || e+=" -e NCCL_DEBUG=$NCCL_DEBUG -e NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,NET,GRAPH,ENV}"
  echo "$e"
}
