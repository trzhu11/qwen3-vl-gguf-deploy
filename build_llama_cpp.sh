#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_DIR="${1:-${LLAMA_CPP_SOURCE_DIR:-${SCRIPT_DIR}/llama.cpp}}"
BUILD_DIR="${BUILD_DIR:-${SOURCE_DIR}/build}"

resolve_cmake() {
  if [[ -n "${CMAKE_BIN:-}" ]]; then
    printf '%s\n' "${CMAKE_BIN}"
    return 0
  fi

  command -v cmake
}

resolve_nvcc() {
  if [[ -n "${CUDA_BIN_DIR:-}" && -x "${CUDA_BIN_DIR}/nvcc" ]]; then
    printf '%s\n' "${CUDA_BIN_DIR}/nvcc"
    return 0
  fi

  if [[ -n "${CUDA_TOOLKIT_ROOT_DIR:-}" && -x "${CUDA_TOOLKIT_ROOT_DIR}/bin/nvcc" ]]; then
    printf '%s\n' "${CUDA_TOOLKIT_ROOT_DIR}/bin/nvcc"
    return 0
  fi

  if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
    printf '%s\n' "${CUDA_HOME}/bin/nvcc"
    return 0
  fi

  if [[ -n "${CUDA_PATH:-}" && -x "${CUDA_PATH}/bin/nvcc" ]]; then
    printf '%s\n' "${CUDA_PATH}/bin/nvcc"
    return 0
  fi

  if command -v nvcc >/dev/null 2>&1; then
    command -v nvcc
    return 0
  fi

  for candidate in /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
    if [[ -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done

  return 1
}

if [[ ! -d "${SOURCE_DIR}" ]]; then
  echo "llama.cpp source dir not found: ${SOURCE_DIR}" >&2
  echo "Set LLAMA_CPP_SOURCE_DIR or pass the source dir as the first argument." >&2
  exit 1
fi

CMAKE_BIN="$(resolve_cmake || true)"
if [[ -z "${CMAKE_BIN}" || ! -x "${CMAKE_BIN}" ]]; then
  echo "cmake not found. Install cmake or set CMAKE_BIN=/path/to/cmake." >&2
  exit 1
fi

NVCC_BIN="$(resolve_nvcc || true)"
if [[ -z "${NVCC_BIN}" || ! -x "${NVCC_BIN}" ]]; then
  echo "nvcc not found. Install CUDA toolkit or set CUDA_BIN_DIR=/path/to/cuda/bin or CUDA_TOOLKIT_ROOT_DIR=/path/to/cuda." >&2
  exit 1
fi

CUDA_TOOLKIT_ROOT_DIR="${CUDA_TOOLKIT_ROOT_DIR:-$(cd "$(dirname "${NVCC_BIN}")/.." && pwd)}"
export PATH="$(dirname "${NVCC_BIN}"):${PATH}"

echo "Building llama.cpp with:"
echo "- source: ${SOURCE_DIR}"
echo "- build: ${BUILD_DIR}"
echo "- cmake: ${CMAKE_BIN}"
echo "- nvcc: ${NVCC_BIN}"
echo "- cuda root: ${CUDA_TOOLKIT_ROOT_DIR}"

"${CMAKE_BIN}" -S "${SOURCE_DIR}" -B "${BUILD_DIR}" \
  -DGGML_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="${NVCC_BIN}" \
  -DCUDAToolkit_ROOT="${CUDA_TOOLKIT_ROOT_DIR}"

"${CMAKE_BIN}" --build "${BUILD_DIR}" -j --target llama-server llama-mtmd-cli

echo "Build completed."
echo "Set LLAMA_CPP_BIN_DIR=${BUILD_DIR}/bin"
