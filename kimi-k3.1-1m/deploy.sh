#!/usr/bin/env bash
# Multi-node 15-stage pipeline orchestrator for Kimi-K3.1-Pro-DERISKED-v2 (1,042B MoE, 1M context + lossless DSpark)
# on 15x NVIDIA GB10 (Switch A 8 nodes + Switch B 7 nodes + 3x 200GbE dual-rail cross-island DAC links).
#
# Usage:
#   NODES_CONF=../docs/nodes.conf bash deploy.sh {plan|fabric|stage-weights|nccl-bench|start|wait|smoke|status|stop}
#
# Optional environment variables:
#   NODES_CONF          Path to node inventory file (defaults to node01..node15 SSH aliases)
#   HEAD_ADDR           Management IP/hostname of rank-0 head node reachable by all workers (auto-detected if omitted)
#   MGMT_IF             Management NIC interface name for Gloo bootstrap (auto-detected on head if omitted)
#   CLUSTER_API_KEY     Optional Bearer API key for the OpenAI server on rank 0 (also accepts API_KEY)
#   MODEL_ROOT          Parent model directory on nodes (default: /srv/models)
#   CACHE_ROOT          Persistent cache directory on nodes (default: /srv/cache/kimi)
#   DOWN_LINKS          Comma-separated down cross-island links for automatic failover onto link-3-15
#   CONTEXT_LEN         1048576 (native 1M context)
#   MAX_TOTAL_TOKENS    1048704
#   SPEC_MODE           dspark (default, lossless gamma=7) | none

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TOPO_PY="$HERE/topology.py"
EDGE_SHIM="$HERE/pp_edge_roce.py"

# Immutable container image & model revisions (pinned by digest & commit SHA)
SGLANG_IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang@sha256:56e4024e21c35266192fd4c3313f39960156fcee1bee6aa8aab293e65131d838}"
MODEL_REPO="Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2"
MODEL_REV="85018f0b8b8724ae033e283a58e4562b7b6e2584"
MODEL_NAME="${MODEL_NAME:-Kimi-K3.1-Pro-DERISKED-v2}"
SERVED_NAME="${SERVED_NAME:-Kimi-K3.1-Pro-DERISKED-v2}"
DSPARK_NAME="${DSPARK_NAME:-Kimi-K3.1-Pro-DSpark}"
DSPARK_REV="50f5a10c9385fb9a225c534dda8f7a1f5ae87110"

NODES_CONF="${NODES_CONF:-}"
DOWN_LINKS="${DOWN_LINKS:-}"
MODEL_ROOT="${MODEL_ROOT:-/srv/models}"
CACHE_ROOT="${CACHE_ROOT:-/srv/cache/kimi}"
CLUSTER_API_KEY="${CLUSTER_API_KEY:-${API_KEY:-}}"

TRANSPORT="${TRANSPORT:-edge-roce}"
SPEC_MODE="${SPEC_MODE:-dspark}"
DSPARK_VERIFY_TOKENS="${DSPARK_VERIFY_TOKENS:-8}"
CONTEXT_LEN="${CONTEXT_LEN:-1048576}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-1048704}"
MAX_MAMBA_CACHE="${MAX_MAMBA_CACHE:-2}"
MAX_RUNNING_REQS="${MAX_RUNNING_REQS:-2}"
CHUNKED_PREFILL="${CHUNKED_PREFILL:-512}"
MEM_FRAC="${MEM_FRAC:-0.997}"
PORT="${PORT:-8000}"
DIST_PORT="${DIST_PORT:-29550}"
CONTAINER_NAME="${CONTAINER_NAME:-kimi-k31-pp}"

ts() { date '+%F %T'; }

kssh() {
  local host=$1; shift
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "$@"
}

load_plan() {
  eval "$(python3 "$TOPO_PY" emit-env --nodes-conf "$NODES_CONF" --down-links "$DOWN_LINKS")"
}

unpack_stage() {
  local r=$1 spec
  eval "spec=\$STAGE_${r}_SPEC"
  IFS='|' read -r S_NODE S_ISLAND S_SWPORT S_SWIFA S_SWIPA S_SWIFB S_SWIPB \
    S_HCAS S_NEXT_HCAS S_PREV_HCAS S_STORAGE S_LSTART S_LEND S_SHARDS S_DLINKS \
    S_NEXT_IP S_PREV_LOCAL_IP S_PPRANK S_SWHCAS <<EOF
$spec
EOF
}

resolve_head_mgmt() {
  if [ -z "${HEAD_ADDR:-}" ]; then
    HEAD_ADDR=$(kssh "$PLAN_HEAD" "ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if(\$i==\"src\"){print \$(i+1); exit}}'")
  fi
  if [ -z "${MGMT_IF:-}" ]; then
    MGMT_IF=$(kssh "$PLAN_HEAD" "ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if(\$i==\"dev\"){print \$(i+1); exit}}'")
  fi
}

nccl_envs_for_rank() {
  local r=$1 mgmt_if=$2
  unpack_stage "$r"
  printf '%s\n' \
    "GLOO_SOCKET_IFNAME=$mgmt_if" \
    "TP_SOCKET_IFNAME=${S_SWIFA:-$mgmt_if}" \
    "CUDA_MODULE_LOADING=LAZY" \
    "NCCL_NET_PLUGIN=none" \
    "NCCL_IGNORE_CPU_AFFINITY=1" \
    "NCCL_NVLS_ENABLE=0" \
    "TORCH_NCCL_AVOID_RECORD_STREAMS=1" \
    "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0" \
    "PYTHONPATH=/kimi-shim"
  if [ "$SPEC_MODE" = "dspark" ]; then
    printf '%s\n' \
      "SGLANG_ENABLE_PP_SPEC=1" \
      "KIMI_ENABLE_PP_DSPARK=1" \
      "SGLANG_RAGGED_VERIFY_MODE=static" \
      "SGLANG_DSPARK_USE_GREEDY_DRAFT=1"
  fi
  printf '%s\n' \
    "NCCL_SOCKET_IFNAME=${S_SWIFA:-$mgmt_if}" \
    "NCCL_IB_DISABLE=1" \
    "NCCL_IB_GID_INDEX=3" \
    "NCCL_IB_HCA=$S_HCAS" \
    "NCCL_IB_MERGE_NICS=0" \
    "NCCL_MAX_NCHANNELS=1" \
    "NCCL_RUNTIME_CONNECT=1" \
    "NCCL_BUFFSIZE=65536" \
    "KIMI_SW_IFACE=$S_SWIFA" \
    "KIMI_SW_HCAS=$S_SWHCAS" \
    "KIMI_LOCAL_SW_IP=$S_SWIPA" \
    "KIMI_NEXT_HCAS=$S_NEXT_HCAS" \
    "KIMI_PREV_HCAS=$S_PREV_HCAS" \
    "KIMI_NEXT_IP=$S_NEXT_IP" \
    "KIMI_PREV_LOCAL_IP=$S_PREV_LOCAL_IP" \
    "KIMI_META_BASE_PORT=29620" \
    "KIMI_PP_EDGE_ROCE=1"
}

sglang_args_for_rank() {
  local r=$1 head_addr=$2
  printf '%s\n' \
    -m sglang.launch_server \
    --model-path /model \
    --served-model-name "$SERVED_NAME" \
    --trust-remote-code \
    --tp-size "$PLAN_TP_SIZE" \
    --pp-size "$PLAN_PP_SIZE" \
    --nnodes "$PLAN_WORLD_SIZE" \
    --node-rank "$r" \
    --dist-init-addr "$head_addr:$DIST_PORT" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --moe-runner-backend marlin \
    --dsa-prefill-backend triton \
    --dsa-decode-backend triton \
    --kv-cache-dtype fp8_e4m3 \
    --weight-loader-drop-cache-after-load \
    --disable-prefill-cuda-graph \
    --disable-decode-cuda-graph \
    --disable-radix-cache \
    --disable-custom-all-reduce \
    --disable-multimodal \
    --chunked-prefill-size "$CHUNKED_PREFILL" \
    --max-prefill-tokens "$CHUNKED_PREFILL" \
    --max-running-requests "$MAX_RUNNING_REQS" \
    --max-total-tokens "$MAX_TOTAL_TOKENS" \
    --max-mamba-cache-size "$MAX_MAMBA_CACHE" \
    --context-length "$CONTEXT_LEN" \
    --mem-fraction-static "$MEM_FRAC" \
    --watchdog-timeout 1800 \
    --enable-metrics \
    --reasoning-parser kimi_k3 \
    --tool-call-parser kimi_k3
  if [ "$SPEC_MODE" = "dspark" ]; then
    printf '%s\n' \
      --speculative-algorithm DSPARK \
      --speculative-draft-model-path /dspark \
      --speculative-num-draft-tokens "$DSPARK_VERIFY_TOKENS" \
      --linear-attn-verify-backend triton \
      --speculative-draft-attention-backend triton \
      --enable-linear-replayssm-spec
  fi
  [ "$r" = "0" ] && [ -n "$CLUSTER_API_KEY" ] && printf '%s\n' --api-key "$CLUSTER_API_KEY"
}

cmd_fabric() {
  local sub=${1:-check}
  load_plan
  local r=0
  while [ "$r" -lt "$PLAN_WORLD_SIZE" ]; do
    unpack_stage "$r"
    if [ "$sub" = "apply" ]; then
      echo "[r$r $S_NODE] applying non-overlapping /24 RoCEv2 profiles..."
      kssh "$S_NODE" bash -s -- "$S_SWIFA" "$S_SWIPA" "$S_SWIFB" "$S_SWIPB" "$S_DLINKS" <<'EOF'
set -euo pipefail
swifa=$1 swipa=$2 swifb=$3 swipb=$4 dlinks=$5
for old in $(nmcli -g NAME con show | grep -E '^kimi-(sw|link)-' || true); do
  nmcli con delete "$old" >/dev/null 2>&1 || true
done
for spec in "kimi-sw-a $swifa $swipa" "kimi-sw-b $swifb $swipb"; do
  set -- $spec
  nmcli con add type ethernet ifname "$2" con-name "$1" connection.autoconnect yes \
    ipv4.method manual ipv4.addresses "$3/24" ipv4.never-default yes ipv4.ignore-auto-dns yes \
    ipv6.method disabled 802-3-ethernet.mtu 1500 >/dev/null
  nmcli con up "$1" >/dev/null
done
if [ -n "$dlinks" ]; then
  IFS=';' read -ra items <<< "$dlinks"
  for item in "${items[@]}"; do
    IFS=':' read -r lid _ lifa lipa lifb lipb <<< "$item"
    for spec in "kimi-${lid}-a $lifa $lipa" "kimi-${lid}-b $lifb $lipb"; do
      set -- $spec
      nmcli con add type ethernet ifname "$2" con-name "$1" connection.autoconnect yes \
        ipv4.method manual ipv4.addresses "$3/24" ipv4.never-default yes ipv4.ignore-auto-dns yes \
        ipv6.method disabled 802-3-ethernet.mtu 1500 >/dev/null
      nmcli con up "$1" >/dev/null
    done
  done
fi
EOF
    else
      echo "[r$r $S_NODE] checking RoCEv2 GIDs ($S_HCAS) & next hop ($S_NEXT_IP)..."
      kssh "$S_NODE" bash -s -- "$S_HCAS" "$S_NEXT_IP" <<'EOF'
set -euo pipefail
hcas=$1 next_ip=$2
for hca in $(echo "$hcas" | tr , ' '); do
  grep -qi 'ffff:0a14:' /sys/class/infiniband/$hca/ports/1/gids/* \
    || { echo "MISSING 10.20.x RoCEv2 GID on $hca"; exit 2; }
done
ping -c1 -W1 "$next_ip" >/dev/null
echo "  OK -> $next_ip"
EOF
    fi
    r=$((r + 1))
  done
}

cmd_stage_weights() {
  load_plan
  local tmpdir
  tmpdir=$(mktemp -d)
  trap 'rm -rf "$tmpdir"' RETURN

  echo "$(ts) Fetching full index from Island-A seed ($PLAN_SEED_A:$MODEL_ROOT/$MODEL_NAME)..."
  kssh "$PLAN_SEED_A" "cat '$MODEL_ROOT/$MODEL_NAME/model.safetensors.index.json'" > "$tmpdir/full.index.json"

  local r=0
  while [ "$r" -lt "$PLAN_WORLD_SIZE" ]; do
    python3 "$TOPO_PY" write-stage-index \
      --nodes-conf "$NODES_CONF" --down-links "$DOWN_LINKS" \
      --full-index "$tmpdir/full.index.json" \
      --out-index "$tmpdir/stage-$r.index.json" \
      --pp-rank "$r"
    r=$((r + 1))
  done

  local seed_a_ip seed_b_ip
  seed_a_ip=$(kssh "$PLAN_SEED_A" "ip -4 -o addr show | awk '/10\.20\.11\./ {sub(/\/.*/, \"\", \$4); print \$4; exit}'")
  seed_b_ip=$(kssh "$PLAN_SEED_B" "ip -4 -o addr show | awk '/10\.20\.21\./ {sub(/\/.*/, \"\", \$4); print \$4; exit}'")

  kssh "$PLAN_SEED_A" "ss -Hltn 'sport = :18081' | grep -q . || (setsid nohup python3 -m http.server 18081 --bind $seed_a_ip --directory '$MODEL_ROOT/$MODEL_NAME' >/var/tmp/kimi-wt-a.log 2>&1 </dev/null & echo \$! >/var/tmp/kimi-wt-a.pid; sleep 1)"
  if kssh "$PLAN_SEED_B" "[ -d '$MODEL_ROOT/$MODEL_NAME-seed' ]"; then
    kssh "$PLAN_SEED_B" "ss -Hltn 'sport = :18083' | grep -q . || (setsid nohup python3 -m http.server 18083 --bind $seed_b_ip --directory '$MODEL_ROOT/$MODEL_NAME-seed' >/var/tmp/kimi-wt-b.log 2>&1 </dev/null & echo \$! >/var/tmp/kimi-wt-b.pid; sleep 1)"
  fi

  r=0
  while [ "$r" -lt "$PLAN_WORLD_SIZE" ]; do
    unpack_stage "$r"
    local stage_dir="$MODEL_ROOT/${MODEL_NAME}-stage"
    kssh "$S_NODE" "mkdir -p '$CACHE_ROOT' && cat > '$CACHE_ROOT/model.safetensors.index.json'" < "$tmpdir/stage-$r.index.json"
    if [ "$S_STORAGE" = "island-nfs-ro" ]; then
      kssh "$PLAN_SEED_A" "grep -qsF '$MODEL_ROOT/$MODEL_NAME ' /etc/exports || echo '$MODEL_ROOT/$MODEL_NAME 10.20.0.0/16(ro,sync,no_subtree_check,no_root_squash)' >> /etc/exports; exportfs -ra"
      kssh "$S_NODE" "mkdir -p '$stage_dir'; mountpoint -q '$stage_dir' || mount -t nfs -o ro,vers=4,nconnect=4 '$seed_a_ip:$MODEL_ROOT/$MODEL_NAME' '$stage_dir'"
      echo "  [r$r $S_NODE] mounted 200GbE read-only NFS ($seed_a_ip -> $stage_dir)"
    else
      local base_url="http://$seed_a_ip:18081"
      [ "$S_ISLAND" = "B" ] && base_url="http://$seed_b_ip:18083"
      kssh "$S_NODE" python3 - "$base_url" "$MODEL_ROOT/$MODEL_NAME" "$MODEL_ROOT/$MODEL_NAME-seed" "$stage_dir" "$CACHE_ROOT/model.safetensors.index.json" "$S_SHARDS" <<'EOF'
import os, shutil, subprocess, sys
base, full_d, seed_d, stage_d, idx_p, shards_csv = sys.argv[1:7]
want = set(shards_csv.split(","))
os.makedirs(stage_d, exist_ok=True)
shutil.copy2(idx_p, os.path.join(stage_d, "model.safetensors.index.json"))
src = full_d if os.path.isfile(os.path.join(full_d, "config.json")) else (seed_d if os.path.isfile(os.path.join(seed_d, "config.json")) else None)
if src:
    for fn in os.listdir(src):
        if fn in ("model.safetensors.index.json", "SHA256SUMS") or fn.startswith("."): continue
        if fn.endswith(".safetensors") and fn not in want: continue
        dp = os.path.join(stage_d, fn)
        if not os.path.exists(dp): os.link(os.path.realpath(os.path.join(src, fn)), dp)
else:
    for fn in ["config.json", "tokenizer.json", "tokenizer_config.json", "tiktoken.model", "generation_config.json"] + sorted(want):
        dp = os.path.join(stage_d, fn)
        if os.path.isfile(dp) and (not fn.endswith(".safetensors") or os.path.getsize(dp) > (1 << 28)): continue
        subprocess.run(["curl", "-fsS", "-o", dp + ".part", f"{base}/{fn}"], check=False)
        if os.path.isfile(dp + ".part") and os.path.getsize(dp + ".part") > 0: os.replace(dp + ".part", dp)
EOF
      echo "  [r$r $S_NODE] staged $(echo "$S_SHARDS" | tr , ' ' | wc -w | tr -d ' ') shards in $stage_dir"
    fi
    r=$((r + 1))
  done
  kssh "$PLAN_SEED_A" "[ -f /var/tmp/kimi-wt-a.pid ] && kill \$(cat /var/tmp/kimi-wt-a.pid) 2>/dev/null; rm -f /var/tmp/kimi-wt-a.pid" || true
  kssh "$PLAN_SEED_B" "[ -f /var/tmp/kimi-wt-b.pid ] && kill \$(cat /var/tmp/kimi-wt-b.pid) 2>/dev/null; rm -f /var/tmp/kimi-wt-b.pid" || true
}

cmd_nccl_bench() {
  load_plan
  resolve_head_mgmt
  echo "$(ts) Running $PLAN_PP_SIZE-hop isolated-DSO 200GbE ring check across: ${PLAN_NODES[*]}"
  local r=0 pids=()
  while [ "$r" -lt "$PLAN_PP_SIZE" ]; do
    unpack_stage "$r"
    kssh "$S_NODE" "mkdir -p /srv/cache/kimi-shim && cat > /srv/cache/kimi-shim/sitecustomize.py" < "$EDGE_SHIM"
    r=$((r + 1))
  done

  local order=()
  r=1; while [ "$r" -lt "$PLAN_PP_SIZE" ]; do order+=("$r"); r=$((r + 1)); done; order+=(0)
  for r in "${order[@]}"; do
    unpack_stage "$r"
    local node_mgmt
    node_mgmt=$(kssh "$S_NODE" "ip -4 route get '$HEAD_ADDR' 2>/dev/null | awk '{for(i=1;i<=NF;i++) if(\$i==\"dev\"){print \$(i+1); exit}}'")
    [ -z "$node_mgmt" ] && node_mgmt="$MGMT_IF"
    local envs_args=() e
    while IFS= read -r e; do envs_args+=(-e "$e"); done < <(nccl_envs_for_rank "$r" "$node_mgmt")
    kssh "$S_NODE" bash -s -- "$SGLANG_IMAGE" "$r" "$PLAN_PP_SIZE" "$HEAD_ADDR" "$DIST_PORT" "${envs_args[@]}" <<'EOF' &
set -euo pipefail
img=$1 rank=$2 ws=$3 master=$4 port=$5; shift 5
docker rm -f kimi-nccl-bench >/dev/null 2>&1 || true
docker run --rm --name kimi-nccl-bench --privileged --gpus all --device /dev/infiniband \
  --network host --ipc host --ulimit memlock=-1:-1 \
  -v /srv/cache/kimi-shim:/kimi-shim:ro \
  "$@" -e MASTER_ADDR="$master" -e MASTER_PORT="$port" -e RANK="$rank" -e WORLD_SIZE="$ws" \
  --entrypoint python3 "$img" -c '
import glob, os, time, nvidia.nccl, torch, torch.distributed as dist, sitecustomize as sc
os.environ["SGLANG_NCCL_SO_PATH"] = sorted(glob.glob(list(nvidia.nccl.__path__)[0] + "/lib/libnccl.so*"))[0]
rank, ws = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(0); dev = torch.device("cuda:0")
dist.init_process_group("gloo")
nxt, prv = (rank + 1) % ws, (rank - 1) % ws
edge = sc.build_ring_edge_pynccl_comms(list(range(ws)), rank, dev, os.environ["KIMI_NEXT_HCAS"], os.environ["KIMI_PREV_HCAS"])
for nbytes, label in ((16384, "16 KiB"), (16777216, "16 MiB")):
    nel = nbytes // 4; buf = torch.empty(nel, dtype=torch.float32, device=dev)
    for lap in range(6):
        if lap == 1: torch.cuda.synchronize(); t0 = time.perf_counter()
        s_comm, s_peer = edge[nxt]; r_comm, r_peer = edge[prv]
        if rank == 0:
            src = torch.arange(nel, dtype=torch.float32, device=dev) + float(lap)
            s_comm.send(src, s_peer); r_comm.recv(buf, r_peer)
            assert float((buf - (src + float(ws - 1))).abs().max().item()) == 0.0
        else:
            r_comm.recv(buf, r_peer); buf.add_(1.0); s_comm.send(buf, s_peer)
    torch.cuda.synchronize()
    if rank == 0:
        dt = (time.perf_counter() - t0) / 5.0
        print(f"RING {ws} hops | {label:>6} | {dt*1000:7.2f} ms/lap | {(dt/ws)*1e6:6.1f} us/hop | PASS", flush=True)
dist.destroy_process_group()
'
EOF
    pids+=($!)
    sleep 0.25
  done
  local p rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return "$rc"
}

cmd_start() {
  load_plan
  resolve_head_mgmt
  echo "$(ts) Launching $SERVED_NAME ($PLAN_TOPO, context=$CONTEXT_LEN, spec=$SPEC_MODE) across ${PLAN_NODES[*]} ..."

  local r=0
  while [ "$r" -lt "$PLAN_WORLD_SIZE" ]; do
    unpack_stage "$r"
    kssh "$S_NODE" "mkdir -p /srv/cache/kimi-shim && cat > /srv/cache/kimi-shim/sitecustomize.py" < "$EDGE_SHIM"
    r=$((r + 1))
  done

  local order=()
  r=1; while [ "$r" -lt "$PLAN_WORLD_SIZE" ]; do order+=("$r"); r=$((r + 1)); done; order+=(0)

  for r in "${order[@]}"; do
    unpack_stage "$r"
    local node_mgmt
    node_mgmt=$(kssh "$S_NODE" "ip -4 route get '$HEAD_ADDR' 2>/dev/null | awk '{for(i=1;i<=NF;i++) if(\$i==\"dev\"){print \$(i+1); exit}}'")
    [ -z "$node_mgmt" ] && node_mgmt="$MGMT_IF"

    local envs_list=() sargs_list=() x
    while IFS= read -r x; do envs_list+=("$x"); done < <(nccl_envs_for_rank "$r" "$node_mgmt")
    envs_list+=(
      "SGLANG_PP_LAYER_PARTITION=$PLAN_PARTITION"
      "SGLANG_WARMUP_BF16_GEMM_MAX_M=$CHUNKED_PREFILL"
      "HF_HUB_OFFLINE=1"
      "TRANSFORMERS_OFFLINE=1"
      "HF_HOME=/cache/huggingface"
      "XDG_CACHE_HOME=/cache"
      "TRITON_CACHE_DIR=/cache/triton"
      "TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor"
      "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    )
    while IFS= read -r x; do sargs_list+=("$x"); done < <(sglang_args_for_rank "$r" "$HEAD_ADDR")

    kssh "$S_NODE" bash -s -- "$CONTAINER_NAME" "$SGLANG_IMAGE" "$MODEL_ROOT/${MODEL_NAME}-stage" "$MODEL_ROOT/$DSPARK_NAME" "$CACHE_ROOT" "${DROP_CACHES:-0}" "$(printf '%q ' "${envs_list[@]}")" "$(printf '%q ' "${sargs_list[@]}")" <<'EOF'
set -euo pipefail
cname=$1 img=$2 stage_d=$3 dsp_d=$4 cache_r=$5 drop=$6 envs_str=$7 sargs_str=$8
eval "ENVS=($envs_str)"
eval "SARGS=($sargs_str)"
docker rm -f "$cname" >/dev/null 2>&1 || true
[ "$drop" = "1" ] && { sync; echo 3 > /proc/sys/vm/drop_caches; }
mkdir -p "$cache_r/sglang" "$cache_r/root-cache" /srv/cache/kimi-shim
NCCL_SO=$(docker run --rm --entrypoint python3 "$img" -c 'import glob,nvidia.nccl; print(sorted(glob.glob(list(nvidia.nccl.__path__)[0]+"/lib/libnccl.so*"))[0])')
D=(
  --name "$cname" --restart no --privileged --gpus all --device /dev/infiniband
  --network host --ipc host --shm-size 32g
  --ulimit memlock=-1:-1 --ulimit stack=67108864
  -v "$stage_d:/model:ro"
  -v "$cache_r/model.safetensors.index.json:/model/model.safetensors.index.json:ro"
  -v "$cache_r/sglang:/cache"
  -v "$cache_r/root-cache:/root/.cache"
  -v "/srv/cache/kimi-shim:/kimi-shim:ro"
  -e "SGLANG_NCCL_SO_PATH=$NCCL_SO"
)
[ -d "$dsp_d" ] && D+=(-v "$dsp_d:/dspark:ro")
for e in "${ENVS[@]}"; do D+=(-e "$e"); done
docker run -d "${D[@]}" --entrypoint python3 "$img" "${SARGS[@]}" >/dev/null
echo "  started $cname on $(hostname)"
EOF
    [ "$r" = "$((PLAN_WORLD_SIZE - 1))" ] && sleep 2
  done
  echo "$(ts) All $PLAN_WORLD_SIZE stages launched. Run: bash deploy.sh wait"
}

cmd_wait() {
  load_plan
  resolve_head_mgmt
  echo "$(ts) Waiting for http://$HEAD_ADDR:$PORT/health ..."
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 3 "http://$HEAD_ADDR:$PORT/health" >/dev/null 2>&1; then
      echo "$(ts) READY: http://$HEAD_ADDR:$PORT/v1"
      return 0
    fi
    sleep 5
  done
  echo "Timed out waiting for readiness" >&2
  return 1
}

cmd_smoke() {
  load_plan
  resolve_head_mgmt
  local auth=()
  [ -n "$CLUSTER_API_KEY" ] && auth=(-H "Authorization: Bearer $CLUSTER_API_KEY")
  curl -fsS "${auth[@]}" -H "Content-Type: application/json" \
    "http://$HEAD_ADDR:$PORT/v1/chat/completions" \
    -d "{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exact string OK.\"}],\"temperature\":0,\"max_tokens\":16}"
  echo
}

cmd_status() {
  load_plan
  local r=0
  while [ "$r" -lt "$PLAN_WORLD_SIZE" ]; do
    unpack_stage "$r"
    printf "r%-2d %-8s " "$r" "$S_NODE"
    kssh "$S_NODE" "docker ps --filter name='^/${CONTAINER_NAME}$' --format '{{.Status}}' | head -n1; free -h | awk '/^Mem:/ {printf \"  UMA %s / %s\n\", \$3, \$2}'" | tr '\n' ' '
    echo
    r=$((r + 1))
  done
}

cmd_stop() {
  load_plan
  local r=0 pids=()
  while [ "$r" -lt "$PLAN_WORLD_SIZE" ]; do
    unpack_stage "$r"
    kssh "$S_NODE" "docker rm -f '$CONTAINER_NAME' >/dev/null 2>&1 || true" &
    pids+=($!)
    r=$((r + 1))
  done
  local p; for p in "${pids[@]}"; do wait "$p" || true; done
  echo "$(ts) Stopped $CONTAINER_NAME across all $PLAN_WORLD_SIZE nodes."
}

case "${1:-plan}" in
  plan)          python3 "$TOPO_PY" plan --nodes-conf "$NODES_CONF" --down-links "$DOWN_LINKS" ;;
  fabric)        shift; cmd_fabric "${1:-check}" ;;
  stage-weights) cmd_stage_weights ;;
  nccl-bench)    cmd_nccl_bench ;;
  start)         cmd_start ;;
  wait)          cmd_wait ;;
  smoke)         cmd_smoke ;;
  status)        cmd_status ;;
  stop)          cmd_stop ;;
  *) echo "Usage: $0 {plan|fabric [apply|check]|stage-weights|nccl-bench|start|wait|smoke|status|stop}" >&2; exit 2 ;;
esac
