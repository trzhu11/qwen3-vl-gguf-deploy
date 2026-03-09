#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 IMAGE_PATH [PROMPT]" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_BIN_DIR="${SCRIPT_DIR}/llama.cpp/build/bin"
IMAGE_PATH="$1"
PROMPT="${2:-Describe this image briefly.}"
MODEL_DIR="${QWEN3_VL_GGUF_DIR:-/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF}"
MODEL_FILE="${MODEL_FILE:-${MODEL_DIR}/Qwen3VL-8B-Instruct-Q8_0.gguf}"
MMPROJ_FILE="${MMPROJ_FILE:-${MODEL_DIR}/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf}"
CTX_SIZE="${CTX_SIZE:-4096}"
GPU_LAYERS="${GPU_LAYERS:-999}"
N_PREDICT="${N_PREDICT:-256}"
TEMP="${TEMP:-0.2}"

resolve_cli_bin() {
  if [[ -n "${LLAMA_MTMD_CLI_BIN:-}" ]]; then
    printf '%s\n' "${LLAMA_MTMD_CLI_BIN}"
    return 0
  fi

  if [[ -n "${LLAMA_CPP_BIN_DIR:-}" && -x "${LLAMA_CPP_BIN_DIR}/llama-mtmd-cli" ]]; then
    printf '%s\n' "${LLAMA_CPP_BIN_DIR}/llama-mtmd-cli"
    return 0
  fi

  if [[ -x "${LOCAL_BIN_DIR}/llama-mtmd-cli" ]]; then
    printf '%s\n' "${LOCAL_BIN_DIR}/llama-mtmd-cli"
    return 0
  fi

  command -v llama-mtmd-cli
}

CLI_BIN="$(resolve_cli_bin || true)"
if [[ -z "${CLI_BIN}" ]]; then
  echo "Could not find llama-mtmd-cli. Set LLAMA_MTMD_CLI_BIN or LLAMA_CPP_BIN_DIR, or build the local llama.cpp checkout first." >&2
  exit 1
fi

if [[ ! -f "${IMAGE_PATH}" ]]; then
  echo "Image not found: ${IMAGE_PATH}" >&2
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

exec "${CLI_BIN}" \
  -m "${MODEL_FILE}" \
  --mmproj "${MMPROJ_FILE}" \
  --image "${IMAGE_PATH}" \
  -p "${PROMPT}" \
  -c "${CTX_SIZE}" \
  -ngl "${GPU_LAYERS}" \
  -n "${N_PREDICT}" \
  --temp "${TEMP}"
