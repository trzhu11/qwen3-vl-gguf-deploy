#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_BIN_DIR="${SCRIPT_DIR}/llama.cpp/build/bin"
MODEL_DIR="${QWEN3_VL_GGUF_DIR:-/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF}"
MODEL_FILE="${MODEL_FILE:-${MODEL_DIR}/Qwen3VL-8B-Instruct-Q8_0.gguf}"
MMPROJ_FILE="${MMPROJ_FILE:-${MODEL_DIR}/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-4096}"
GPU_LAYERS="${GPU_LAYERS:-999}"
PARALLEL="${PARALLEL:-1}"
BATCH_SIZE="${BATCH_SIZE:-256}"
UBATCH_SIZE="${UBATCH_SIZE:-128}"

resolve_server_bin() {
  if [[ -n "${LLAMA_SERVER_BIN:-}" ]]; then
    printf '%s\n' "${LLAMA_SERVER_BIN}"
    return 0
  fi

  if [[ -n "${LLAMA_CPP_BIN_DIR:-}" && -x "${LLAMA_CPP_BIN_DIR}/llama-server" ]]; then
    printf '%s\n' "${LLAMA_CPP_BIN_DIR}/llama-server"
    return 0
  fi

  if [[ -x "${LOCAL_BIN_DIR}/llama-server" ]]; then
    printf '%s\n' "${LOCAL_BIN_DIR}/llama-server"
    return 0
  fi

  command -v llama-server
}

SERVER_BIN="$(resolve_server_bin || true)"
if [[ -z "${SERVER_BIN}" ]]; then
  echo "Could not find llama-server. Set LLAMA_SERVER_BIN or LLAMA_CPP_BIN_DIR, or build the local llama.cpp checkout first." >&2
  exit 1
fi

if [[ ! -f "${MODEL_FILE}" ]]; then
  echo "Model file not found: ${MODEL_FILE}" >&2
  exit 1
fi

if [[ ! -f "${MMPROJ_FILE}" ]]; then
  echo "mmproj file not found: ${MMPROJ_FILE}" >&2
  exit 1
fi

echo "Launching official Qwen3-VL GGUF server"
echo "- server: ${SERVER_BIN}"
echo "- model: ${MODEL_FILE}"
echo "- mmproj: ${MMPROJ_FILE}"
echo "- host: ${HOST}:${PORT}"
echo "- ctx-size: ${CTX_SIZE}"
echo "- gpu-layers: ${GPU_LAYERS}"
echo "- parallel: ${PARALLEL}"
echo "- batch: ${BATCH_SIZE}/${UBATCH_SIZE}"

exec "${SERVER_BIN}" \
  -m "${MODEL_FILE}" \
  --mmproj "${MMPROJ_FILE}" \
  --host "${HOST}" \
  --port "${PORT}" \
  -c "${CTX_SIZE}" \
  -ngl "${GPU_LAYERS}" \
  -np "${PARALLEL}" \
  -b "${BATCH_SIZE}" \
  -ub "${UBATCH_SIZE}"
