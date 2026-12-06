#!/usr/bin/env bash
# Multi-node launcher for Blackfrost-Research/GLM-5.3-DERISKED-RED-FP8 on NVIDIA GB10 (Blackwell SM121).
#
# Usage:
#   NODES_CONF=../docs/nodes.conf bash deploy.sh {plan|fabric-check|start|wait|smoke|bench|status|stop}
#
# Optional environment variables:
#   NODES_CONF          Path to node inventory file (defaults to node01..node15 SSH aliases)
#   MODEL_ROOT          Cluster model parent directory on nodes (default: /srv/models)
#   CACHE_ROOT          Persistent JIT/compile cache directory on nodes (default: /srv/cache/glm53)
#   CLUSTER_API_KEY     Optional Bearer API key for the OpenAI server on rank 0
#   SPEC_MODE           dflash (default, 8-token block diffusion) | nextn (native MTP-3) | none
#   CONTEXT_LEN         131072 (default 128K for tp8)
#   MAX_TOTAL_TOKENS    131200 (default exact 128K KV pool cap to preserve >4.5 GiB UMA headroom)
#   MEM_FRAC            0.915

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TOPO_PY="$HERE/topology.py"

# Immutable container image & model revisions (pinned by digest & commit SHA)
SGLANG_IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang@sha256:56e4024e21c35266192fd4c3313f39960156fcee1bee6aa8aab293e65131d838}"
MODEL_REPO="Blackfrost-Research/GLM-5.3-DERISKED-RED-FP8"
MODEL_REV="1f452641878417d5fe261871c68a55e01883f545"
MODEL_NAME="${MODEL_NAME:-GLM-5.3-DERISKED-RED-FP8}"
SERVED_NAME="${SERVED_NAME:-GLM-5.3-DERISKED-RED-FP8}"
DFLASH_NAME="${DFLASH_NAME:-GLM-5.3-DFlash2}"
DFLASH_REV="425aa615ce320caac34400208b30808c8f14f76c"

MODEL_ROOT="${MODEL_ROOT:-/srv/models}"
CACHE_ROOT="${CACHE_ROOT:-/srv/cache/glm53}"
NODES_CONF="${NODES_CONF:-}"
CLUSTER_API_KEY="${CLUSTER_API_KEY:-}"

TOPO_MODE="${TOPO_MODE:-tp8}"
SPEC_MODE="${SPEC_MODE:-dflash}"
CONTEXT_LEN="${CONTEXT_LEN:-131072}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-131200}"
MEM_FRAC="${MEM_FRAC:-0.915}"
PORT="${PORT:-8000}"
DIST_PORT="${DIST_PORT:-29540}"
MAX_RUNNING_REQS="${MAX_RUNNING_REQS:-8}"
CHUNKED_PREFILL="${CHUNKED_PREFILL:-4096}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-8192}"
CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-4}"
CONTAINER_NAME="${CONTAINER_NAME:-glm-53-red}"

gssh() {
  local host=$1; shift
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "$@"
}

load_plan() {
  PLAN_JSON=$(python3 "$TOPO_PY" plan --mode "$TOPO_MODE" --context-length "$CONTEXT_LEN" --spec-mode "$SPEC_MODE" --nodes-conf "$NODES_CONF" --json)
  eval "$(python3 -c '
import json, shlex, sys
q = shlex.quote
p = json.loads(sys.stdin.read())
print("PLAN_KIND=" + q(p["topology_kind"]))
print("PLAN_TP=" + str(p["tp_size"]))
print("PLAN_PP=" + str(p["pp_size"]))
print("PLAN_WS=" + str(p["world_size"]))
print("PLAN_HEAD=" + q(p["head_node"]))
for s in p["stages"]:
    r = s["rank"]
    print(f"R_NODE_{r}=" + q(s["node"]))
    print(f"R_SWIFA_{r}=" + q(s["sw_if_a"]))
    print(f"R_SWIFB_{r}=" + q(s["sw_if_b"]))
    print(f"R_SWIPA_{r}=" + q(s["sw_ip_a"]))
    print(f"R_HCAS_{r}=" + q(s["nccl_hcas"]))
    print(f"R_STOR_{r}=" + q(s["storage_mode"]))
    print(f"R_NFS_{r}=" + q(s.get("nfs_server_ip", "")))
' <<<"$PLAN_JSON")"
}

cmd_plan() {
  python3 "$TOPO_PY" plan --mode "$TOPO_MODE" --context-length "$CONTEXT_LEN" --spec-mode "$SPEC_MODE" --nodes-conf "$NODES_CONF"
}

cmd_fabric_check() {
  load_plan
  local problems=0 r
  for (( r=0; r<PLAN_WS; r++ )); do
    eval "local n=\$R_NODE_$r ifa=\$R_SWIFA_$r ifb=\$R_SWIFB_$r hcas=\$R_HCAS_$r"
    local out
    out=$(gssh "$n" "
      c1=\$(cat /sys/class/net/$ifa/carrier 2>/dev/null || echo 0)
      c2=\$(cat /sys/class/net/$ifb/carrier 2>/dev/null || echo 0)
      s1=\$(cat /sys/class/net/$ifa/speed 2>/dev/null || echo 0)
      gok=0
      for h in \$(echo '$hcas' | tr ',' ' '); do
        grep -q 'RoCE v2' /sys/class/infiniband/\$h/ports/1/gid_attrs/types/3 2>/dev/null && gok=\$((gok+1))
      done
      echo \"carrier=\$c1/\$c2 speed=\${s1}Mb roce_gid3=\$gok\"
    " 2>/dev/null || echo "SSH_FAIL")
    echo "  [$n] $out"
    [[ "$out" == *"carrier=1/1"* && "$out" == *"speed=200000Mb"* && "$out" == *"roce_gid3=2"* ]] || problems=$((problems + 1))
  done
  echo "Fabric check complete: $problems problem(s)."
  [ "$problems" -eq 0 ]
}

cmd_start() {
  load_plan
  local r_sync
  for (( r_sync=0; r_sync<PLAN_WS; r_sync++ )); do
    eval "local n_sync=\$R_NODE_$r_sync"
    (tar -cf - -C "$HERE" gb10_configs | gssh "$n_sync" "mkdir -p '$CACHE_ROOT' && tar -xf - -C '$CACHE_ROOT'") &
  done
  wait

  local master_ip="$R_SWIPA_0"
  local spec_args=()
  if [ "$SPEC_MODE" = "nextn" ]; then
    spec_args=(--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4)
  elif [ "$SPEC_MODE" = "dflash" ]; then
    spec_args=(--speculative-algorithm DFLASH --speculative-draft-model-path /dflash --speculative-draft-attention-backend flashinfer --enforce-disable-flashinfer-allreduce-fusion)
  fi

  local pids=() r
  for (( r=0; r<PLAN_WS; r++ )); do
    eval "local n=\$R_NODE_$r fif=\$R_SWIFA_$r hcas=\$R_HCAS_$r stor=\$R_STOR_$r"
    local mdir="$MODEL_ROOT/$MODEL_NAME"
    [ "$stor" = "island-nfs-ro" ] && [ -d "$MODEL_ROOT/${MODEL_NAME}-nfs" ] || true
    local auth_args=()
    [ "$r" -eq 0 ] && [ -n "$CLUSTER_API_KEY" ] && auth_args=(--api-key "$CLUSTER_API_KEY")
    local extra_vols=(-v "$CACHE_ROOT/gb10_configs:/gb10_configs:ro" -e "SGLANG_MOE_CONFIG_DIR=/gb10_configs")
    [ "$SPEC_MODE" = "dflash" ] && extra_vols+=(-v "$MODEL_ROOT/$DFLASH_NAME:/dflash:ro")

    (
      gssh "$n" bash -s -- \
        "$CONTAINER_NAME" "$SGLANG_IMAGE" "$r" "$PLAN_TP" "$PLAN_PP" "$PLAN_WS" \
        "$master_ip" "$DIST_PORT" "$PORT" "$fif" "$hcas" "$MODEL_ROOT" "$MODEL_NAME" \
        "$CACHE_ROOT" "$SERVED_NAME" "$CONTEXT_LEN" "$MAX_TOTAL_TOKENS" "$MEM_FRAC" \
        "$CHUNKED_PREFILL" "$MAX_PREFILL_TOKENS" "$MAX_RUNNING_REQS" "$CUDA_GRAPH_MAX_BS" \
        ${extra_vols[@]+"${extra_vols[@]}"} -- ${spec_args[@]+"${spec_args[@]}"} ${auth_args[@]+"${auth_args[@]}"} <<'EOF'
set -euo pipefail
cname=$1 img=$2 rank=$3 tp=$4 pp=$5 ws=$6 mip=$7 dport=$8 port=$9 fif=${10} hcas=${11}
mroot=${12} mname=${13} croot=${14} sname=${15} ctx=${16} maxtot=${17} mfrac=${18}
cpref=${19} maxpref=${20} maxreq=${21} cgbs=${22}
shift 22

vols=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do vols+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
sargs=("$@")

mdir="$mroot/$mname"
[ -f "$mdir/config.json" ] || mdir="$mroot/${mname}-nfs"
[ -f "$mdir/config.json" ] || { echo "Missing model weights at $mdir" >&2; exit 3; }

docker rm -f "$cname" >/dev/null 2>&1 || true
mkdir -p "$croot/root-cache"

docker run -d \
  --name "$cname" \
  --restart no \
  --privileged \
  --gpus all \
  --device /dev/infiniband \
  --ipc host \
  --network host \
  --shm-size 32g \
  --ulimit memlock=-1:-1 \
  -v "$mdir:/model:ro" \
  -v "$croot/root-cache:/root/.cache" \
  "${vols[@]}" \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e TORCH_CUDA_ARCH_LIST="12.1a" \
  -e CUTE_DSL_ARCH="sm_121a" \
  -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  -e NCCL_SOCKET_IFNAME="$fif" \
  -e GLOO_SOCKET_IFNAME="$fif" \
  -e NCCL_IB_HCA="$hcas" \
  -e NCCL_IB_DISABLE=0 \
  -e NCCL_IB_GID_INDEX=3 \
  -e NCCL_IB_ROCE_VERSION_NUM=2 \
  -e NCCL_NET_PLUGIN=none \
  -e NCCL_IGNORE_CPU_AFFINITY=1 \
  -e SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0 \
  "$img" \
  python3 -m sglang.launch_server \
    --model-path /model \
    --served-model-name "$sname" \
    --trust-remote-code \
    --tp-size "$tp" \
    --pp-size "$pp" \
    --nnodes "$ws" \
    --node-rank "$rank" \
    --dist-init-addr "$mip:$dport" \
    --context-length "$ctx" \
    --max-total-tokens "$maxtot" \
    --mem-fraction-static "$mfrac" \
    --kv-cache-dtype fp8_e4m3 \
    --weight-loader-drop-cache-after-load \
    --disable-prefill-cuda-graph \
    --cuda-graph-max-bs-decode "$cgbs" \
    --chunked-prefill-size "$cpref" \
    --max-prefill-tokens "$maxpref" \
    --max-running-requests "$maxreq" \
    --enable-metrics \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --stream-interval 1 \
    --watchdog-timeout 1800 \
    --host 0.0.0.0 \
    --port "$port" \
    ${sargs[@]+"${sargs[@]}"} >/dev/null
echo "  [rank $rank on $(hostname)] launched $cname"
EOF
    ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
}

cmd_wait() {
  load_plan
  while :; do
    code=$(gssh "$PLAN_HEAD" "curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health" 2>/dev/null || true)
    [ "$code" = "200" ] && { echo "READY -> http://<HEAD_NODE_IP>:$PORT/v1"; return 0; }
    sleep 5
  done
}

cmd_status() {
  load_plan
  local r
  for (( r=0; r<PLAN_WS; r++ )); do
    eval "local n=\$R_NODE_$r ip=\$R_SWIPA_$r"
    gssh "$n" "st=\$(docker ps -a --filter name='^${CONTAINER_NAME}\$' --format '{{.Status}}'); mem=\$(awk '/MemTotal/{t=\$2}/MemAvailable/{a=\$2}END{printf \"%.1f/%.1f GiB\",(t-a)/1048576,t/1048576}' /proc/meminfo); printf '  [r%-2d %-8s %-13s] %s | UMA %s\n' '$r' '$n' '$ip' \"\${st:-stopped}\" \"\$mem\""
  done
}

cmd_stop() {
  load_plan
  local r
  for (( r=0; r<PLAN_WS; r++ )); do
    eval "local n=\$R_NODE_$r"
    gssh "$n" "pkill -9 -f 'sglang.launch_server|sglang::' 2>/dev/null || true; docker rm -f '$CONTAINER_NAME' >/dev/null 2>&1 || true" &
  done
  wait
  echo "Stopped $CONTAINER_NAME across all $PLAN_WS ranks."
}

case "${1:-plan}" in
  plan)         cmd_plan ;;
  fabric-check) cmd_fabric_check ;;
  start)        cmd_start ;;
  wait)         cmd_wait ;;
  status)       cmd_status ;;
  stop)         cmd_stop ;;
  *) echo "Usage: bash deploy.sh {plan|fabric-check|start|wait|status|stop}" >&2; exit 2 ;;
esac
