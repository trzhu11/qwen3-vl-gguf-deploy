#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR="${1:-${LLAMA_CPP_SOURCE_DIR:-$PWD/llama.cpp}}"
BUILD_DIR="${BUILD_DIR:-${SOURCE_DIR}/build}"
CMAKE_BIN="${CMAKE_BIN:-/data1/student/ztr/miniconda3/envs/fvdb/bin/cmake}"
CUDA_BIN_DIR="${CUDA_BIN_DIR:-/usr/local/cuda-12.1/bin}"
CUDA_TOOLKIT_ROOT_DIR="${CUDA_TOOLKIT_ROOT_DIR:-/usr/local/cuda-12.1}"

if [[ ! -d "${SOURCE_DIR}" ]]; then
  echo "llama.cpp source dir not found: ${SOURCE_DIR}" >&2
  echo "Set LLAMA_CPP_SOURCE_DIR or pass the source dir as the first argument." >&2
  exit 1
fi

if [[ ! -x "${CMAKE_BIN}" ]]; then
  echo "cmake not found: ${CMAKE_BIN}" >&2
  exit 1
fi

if [[ ! -x "${CUDA_BIN_DIR}/nvcc" ]]; then
  echo "nvcc not found under: ${CUDA_BIN_DIR}" >&2
  exit 1
fi

export PATH="${CUDA_BIN_DIR}:${PATH}"

echo "Building llama.cpp with:"
echo "- source: ${SOURCE_DIR}"
echo "- build: ${BUILD_DIR}"
echo "- cmake: ${CMAKE_BIN}"
echo "- cuda: ${CUDA_TOOLKIT_ROOT_DIR}"

"${CMAKE_BIN}" -S "${SOURCE_DIR}" -B "${BUILD_DIR}" \
  -DGGML_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="${CUDA_BIN_DIR}/nvcc" \
  -DCUDAToolkit_ROOT="${CUDA_TOOLKIT_ROOT_DIR}"

"${CMAKE_BIN}" --build "${BUILD_DIR}" -j --target llama-server llama-mtmd-cli

echo "Build completed."
echo "Set LLAMA_CPP_BIN_DIR=${BUILD_DIR}/bin"
