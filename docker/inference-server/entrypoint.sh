#!/usr/bin/env bash
set -euo pipefail

log() {
    printf '%s [INFO] entrypoint: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%S)" "$*"
}

: "${HOST:=0.0.0.0}"
: "${VLM_MODEL:=Qwen/Qwen3-VL-2B-Instruct}"
: "${VLM_SERVED_MODEL_NAME:=qwen3-vl}"
: "${VLM_PORT:=8000}"
: "${VLM_MAX_MODEL_LEN:=60000}"
: "${VLM_TENSOR_PARALLEL_SIZE:=1}"
: "${VLM_GPU_MEMORY_UTILIZATION:=0.45}"
: "${VLM_ENFORCE_EAGER:=true}"
: "${DIFFUSION_MODEL:=microsoft/Mage-Flow-Edit-Turbo}"
: "${DIFFUSION_PORT:=8001}"
: "${DIFFUSION_NUM_GPUS:=1}"
export VLLM_TORCH_COMPILE="${VLLM_TORCH_COMPILE:-0}"

api_key_args=()
if [[ -n "${API_KEY:-}" ]]; then
    api_key_args=(--api-key "$API_KEY")
fi

enforce_eager_args=()
if [[ "${VLM_ENFORCE_EAGER,,}" == "true" ]]; then
    enforce_eager_args=(--enforce-eager)
fi

diffusion_name_args=()
if [[ -n "${DIFFUSION_SERVED_MODEL_NAME:-}" ]]; then
    diffusion_name_args=(--served-model-name "$DIFFUSION_SERVED_MODEL_NAME")
fi

read -r -a vlm_extra_args <<< "${VLM_EXTRA_ARGS:-}"
read -r -a diffusion_extra_args <<< "${DIFFUSION_EXTRA_ARGS:-}"

vlm_command=(
    vllm serve "$VLM_MODEL"
    --host "$HOST"
    --port "$VLM_PORT"
    --served-model-name "$VLM_SERVED_MODEL_NAME"
    --max-model-len "$VLM_MAX_MODEL_LEN"
    --tensor-parallel-size "$VLM_TENSOR_PARALLEL_SIZE"
    --gpu-memory-utilization "$VLM_GPU_MEMORY_UTILIZATION"
    "${enforce_eager_args[@]}"
    "${api_key_args[@]}"
    "${vlm_extra_args[@]}"
)

diffusion_command=(
    vllm serve "$DIFFUSION_MODEL"
    --omni
    --host "$HOST"
    --port "$DIFFUSION_PORT"
    "${diffusion_name_args[@]}"
    --num-gpus "$DIFFUSION_NUM_GPUS"
    "${api_key_args[@]}"
    "${diffusion_extra_args[@]}"
)

child_pids=()

stop_servers() {
    log "Stopping inference servers..."
    for pid in "${child_pids[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    wait "${child_pids[@]}" 2>/dev/null || true
}

trap 'stop_servers; exit 143' TERM
trap 'stop_servers; exit 130' INT

start_server() {
    local devices="$1"
    shift
    if [[ -n "$devices" ]]; then
        CUDA_VISIBLE_DEVICES="$devices" "$@" &
    else
        "$@" &
    fi
    child_pids+=("$!")
}

log "Starting VLM server: model=$VLM_MODEL port=$VLM_PORT"
start_server "${VLM_CUDA_VISIBLE_DEVICES:-}" "${vlm_command[@]}"
vlm_pid="${child_pids[0]}"

log "Waiting for VLM server health before loading the diffusion model..."
vlm_health_url="http://127.0.0.1:$VLM_PORT/health"
until python3 -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)' \
    "$vlm_health_url" > /dev/null 2>&1; do
    if ! kill -0 "$vlm_pid" 2>/dev/null; then
        startup_exit_code=0
        wait "$vlm_pid" || startup_exit_code=$?
        log "VLM server exited during startup with code $startup_exit_code."
        exit "$startup_exit_code"
    fi
    sleep 5
done
log "VLM server is healthy."

log "Starting diffusion server: model=$DIFFUSION_MODEL port=$DIFFUSION_PORT"
start_server "${DIFFUSION_CUDA_VISIBLE_DEVICES:-}" "${diffusion_command[@]}"

exit_code=0
wait -n "${child_pids[@]}" || exit_code=$?
log "An inference server exited with code $exit_code. Shutting down."
stop_servers
exit "$exit_code"
