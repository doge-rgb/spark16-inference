#!/usr/bin/env bash
# One inference rank per invocation. The caller owns process placement and networking.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
image=lmsysorg/sglang@sha256:56e4024e21c35266192fd4c3313f39960156fcee1bee6aa8aab293e65131d838
mode=${K3_HEAD_LAYOUT:-separate}
chunk=${PREFILL_CHUNK:-1024}
cache_flags=(--disable-radix-cache)
case "${1:-plan}" in
  plan|start|args)
    case "$mode" in
      separate|joined) context=1048576 capacity=1048704 requests=2 states=2 ;;
      session)
        [[ "$chunk" == 1024 ]] || { echo 'session requires PREFILL_CHUNK=1024' >&2; exit 2; }
        context=1048576 capacity=1048704 requests=1 states=8
        cache_flags=(--mamba-radix-cache-strategy extra_buffer
                     --hybrid-cache-checkpoints-level 2 --enable-cache-report) ;;
      resident6)
        [[ "$chunk" == 1024 ]] || { echo 'resident6 requires PREFILL_CHUNK=1024' >&2; exit 2; }
        context=131072 capacity=131200 requests=1 states=8 ;;
      *) echo 'Invalid K3_HEAD_LAYOUT' >&2; exit 2 ;;
    esac
    if [[ ${1:-plan} == plan ]]; then exec python3 -B "$root/topology.py" --layout "$mode"; fi ;;
  stop|status) ;;
  *) echo 'Use plan, args, start, status or stop' >&2; exit 2 ;;
esac
[[ ${RANK_ID:-} =~ ^([0-9]|1[0-5])$ ]] || { echo 'Set RANK_ID in 0..15' >&2; exit 2; }
name=k31-tp16-rank-$RANK_ID
label=org.k31.inference.rank
case "$1" in
  stop)
    current=$(docker ps -aq --filter "name=^/${name}$" --filter "label=$label=$RANK_ID")
    if [[ -n "$current" ]]; then docker stop -t 60 "$current"; fi
    exit 0 ;;
  status) exec docker ps --filter "name=^/${name}$" --filter "label=$label=$RANK_ID" --format '{{.Status}}' ;;
esac
: "${RENDEZVOUS:?Supply the rank-zero rendezvous host and TCP port}"
: "${K3_SWITCH_HCAS:?Supply the local-switch HCA names separated by commas}"
: "${NCCL_IB_HCA:?Select the interfaces for the TP ring}"
: "${GLOO_SOCKET_IFNAME:?Select the bootstrap interface}"
case "$chunk" in 256|512|1024|2048|4096) ;; *) exit 2 ;; esac
args=( -m sglang.launch_server --model-path /weights --trust-remote-code
       --served-model-name Kimi-K3.1-Pro-DERISKED-v2 --disable-multimodal
       --tp-size 16 --pp-size 1 --ep-size 2 --moe-a2a-backend none
       --nnodes 16 --node-rank "$RANK_ID" --dist-init-addr "$RENDEZVOUS"
       --host "${LISTEN_ADDRESS:-127.0.0.1}" --port "${SERVE_PORT:-8000}"
       --context-length "$context" --max-total-tokens "$capacity" --max-running-requests "$requests"
       --max-mamba-cache-size "$states" --chunked-prefill-size "$chunk" --max-prefill-tokens "$chunk"
       --cuda-graph-max-bs-decode 1 --enable-cudagraph-gc --disable-prefill-cuda-graph
       "${cache_flags[@]}" --disable-custom-all-reduce --weight-loader-drop-cache-after-load
       --moe-runner-backend marlin --dsa-decode-backend triton --dsa-prefill-backend triton
       --kv-cache-dtype fp8_e4m3 --speculative-algorithm DSPARK
       --speculative-draft-model-path /draft --speculative-num-draft-tokens 8
       --speculative-use-block-verification --enable-linear-replayssm-spec
       --linear-attn-verify-backend triton --speculative-draft-attention-backend triton
       --reasoning-parser kimi_k3 --tool-call-parser kimi_k3
       --sleep-on-idle --mem-fraction-static 0.997 --watchdog-timeout 1800 )
if [[ "$1" = args ]]; then printf '%s\n' "${args[@]}"; exit 0; fi
: "${TARGET_DIR:?Read-only target checkpoint directory}"
: "${DRAFT_DIR:?Read-only draft checkpoint directory}"
[[ -f "$TARGET_DIR/model.safetensors.index.json" && -f "$DRAFT_DIR/model.safetensors" ]] || exit 2
exec docker run --rm --detach --pull=never --name "$name" --label "$label=$RANK_ID" \
    --network host --gpus all --device=/dev/infiniband --ulimit memlock=-1:-1 --shm-size=1g \
    -v "$root:/recipe:ro" -v "$TARGET_DIR:/weights:ro" -v "$DRAFT_DIR:/draft:ro" \
    -e K3_TP16_RUN=1 -e "K3_HEAD_LAYOUT=$mode" -e PYTHONPATH=/recipe -e K3_SWITCH_HCAS -e NCCL_IB_HCA \
    -e GLOO_SOCKET_IFNAME -e "NCCL_SOCKET_IFNAME==$GLOO_SOCKET_IFNAME" -e "TP_SOCKET_IFNAME=$GLOO_SOCKET_IFNAME" \
    -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_IB_MERGE_NICS=0 \
    -e NCCL_ALGO=Ring -e NCCL_IB_GID_INDEX="${GID_INDEX:-3}" -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_NET=IB \
    -e OMP_NUM_THREADS=1 -e SGLANG_DSPARK_USE_GREEDY_DRAFT=0 -e SGLANG_SPEC_TP_SYNC=rng \
    -e SGLANG_RAGGED_VERIFY_MODE=static -e SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0 \
    -e SGLANG_WARMUP_TIMEOUT=1800 -e SGLANG_USE_MESSAGE_QUEUE_BROADCASTER=0 \
    -e "SGLANG_WARMUP_BF16_GEMM_MAX_M=$chunk" \
    --entrypoint python3 "$image" "${args[@]}"
