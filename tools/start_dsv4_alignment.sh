#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:?MODEL must point to the W4A8 model directory}"
MODEL_IMPL="${MODEL_IMPL:-python}"
BINARY="${BINARY:-$ROOT_DIR/build/lib.linux-aarch64-cpython-311/xllm/xllm}"
PYTHON_MODEL_PATH="${PYTHON_MODEL_PATH:-$ROOT_DIR/build/lib.linux-aarch64-cpython-311}"
RUN_DIR="${RUN_DIR:?RUN_DIR must be a new per-run directory}"
DUMP_DIR="${DUMP_DIR:-$RUN_DIR/dumps}"
BASE_PORT="${BASE_PORT:-22070}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1:11410}"
WORLD_SIZE="${WORLD_SIZE:-8}"
DEVICE_IDS="${DEVICE_IDS:-0 1 2 3 4 5 6 7}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1800}"

[[ "$MODEL_IMPL" == python || "$MODEL_IMPL" == native ]]
[[ -x "$BINARY" && -d "$MODEL" ]]
mkdir -p "$RUN_DIR" "$DUMP_DIR"

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
if [[ -f /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_xllm_math/bin/set_env.bash ]]; then
  source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_xllm_math/bin/set_env.bash
fi
set -u

port_is_listening() {
  ss -ltnH 2>/dev/null | awk -v suffix=":$1" '$4 ~ suffix "$" {ok=1} END {exit !ok}'
}

cleanup_recorded() {
  local file pid cmd
  for file in "$RUN_DIR"/node_*.pid; do
    [[ -s "$file" ]] || continue
    pid="$(<"$file")"
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    kill -0 "$pid" 2>/dev/null || continue
    cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    [[ "$cmd" == *"$BINARY"* ]] || { echo "skip unrelated pid=$pid" >&2; continue; }
    kill -TERM "$pid" 2>/dev/null || true
  done
  for _ in $(seq 1 30); do
    local live=0
    for file in "$RUN_DIR"/node_*.pid; do
      [[ -s "$file" ]] || continue
      pid="$(<"$file")"
      kill -0 "$pid" 2>/dev/null && live=1
    done
    ((live == 0)) && return 0
    sleep 1
  done
}

cleanup_recorded
for rank in $(seq 0 $((WORLD_SIZE - 1))); do
  port=$((BASE_PORT + rank))
  ! port_is_listening "$port" || { echo "port $port is busy" >&2; exit 1; }
done
master_port="${MASTER_ADDR##*:}"
! port_is_listening "$master_port" || { echo "master port $master_port is busy" >&2; exit 1; }

export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export PYTHONIOENCODING="${PYTHONIOENCODING:-utf-8}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export NPU_MEMORY_FRACTION="${NPU_MEMORY_FRACTION:-0.9}"
export ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE="${ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE:-3}"
export ATB_WORKSPACE_MEM_ALLOC_GLOBAL="${ATB_WORKSPACE_MEM_ALLOC_GLOBAL:-1}"
export ATB_LAYER_INTERNAL_TENSOR_REUSE="${ATB_LAYER_INTERNAL_TENSOR_REUSE:-1}"
export ATB_CONTEXT_WORKSPACE_SIZE="${ATB_CONTEXT_WORKSPACE_SIZE:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export ALLOW_INTERNAL_FORMAT="${ALLOW_INTERNAL_FORMAT:-1}"
export HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-43720}"
export ACL_OP_INIT_MODE="${ACL_OP_INIT_MODE:-1}"
export XLLM_DSV4_DUMP_DIR="$DUMP_DIR"

rank=0
for device in $DEVICE_IDS; do
  ((rank < WORLD_SIZE)) || break
  port=$((BASE_PORT + rank))
  log="$RUN_DIR/node_${rank}.log"
  : > "$log"
  args=(--model "$MODEL" --model_id deepseek_v4 --model_impl "$MODEL_IMPL"
    --host 127.0.0.1 --port "$port" --master_node_addr "$MASTER_ADDR"
    --nnodes "$WORLD_SIZE" --node_rank "$rank"
    --max_memory_utilization "${MAX_MEMORY_UTILIZATION:-0.8}"
    --max_tokens_per_batch "${MAX_TOKENS_PER_BATCH:-2048}"
    --max_seqs_per_batch "${MAX_SEQS_PER_BATCH:-16}" --block_size 128
    --communication_backend hccl --tool_call_parser deepseekv4
    --enable_prefix_cache false --enable_chunked_prefill true
    --enable_schedule_overlap true --enable_graph=false
    --python_graph_backend off --enable_graph_double_buffer false
    --npu_kernel_backend TORCH --ep_size 8 --dp_size 1)
  [[ "$MODEL_IMPL" != python ]] || args+=(--python_model_path "$PYTHON_MODEL_PATH")
  ASCEND_RT_VISIBLE_DEVICES="$device" nohup "$BINARY" "${args[@]}" > "$log" 2>&1 &
  printf '%s\n' "$!" > "$RUN_DIR/node_${rank}.pid"
  printf 'rank=%s device=%s port=%s pid=%s\n' "$rank" "$device" "$port" "$!"
  rank=$((rank + 1))
done

deadline=$((SECONDS + STARTUP_TIMEOUT))
while ((SECONDS < deadline)); do
  alive=1
  for rank in $(seq 0 $((WORLD_SIZE - 1))); do
    kill -0 "$(<"$RUN_DIR/node_${rank}.pid")" 2>/dev/null || alive=0
  done
  if ((alive)) && curl -fsS --max-time 3 "http://127.0.0.1:$BASE_PORT/health" >/dev/null 2>&1; then
    echo "healthy: http://127.0.0.1:$BASE_PORT/health"
    echo "run_dir=$RUN_DIR"
    exit 0
  fi
  sleep 5
done
echo "timed out; logs: $RUN_DIR" >&2
exit 1
