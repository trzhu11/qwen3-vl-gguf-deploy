#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${1:-${SCRIPT_DIR}/llama.cpp}"

if [[ -e "${TARGET_DIR}" && ! -d "${TARGET_DIR}/.git" ]]; then
  echo "Target exists but is not a git repo: ${TARGET_DIR}" >&2
  exit 1
fi

if [[ -d "${TARGET_DIR}/.git" ]]; then
  echo "llama.cpp repo already exists: ${TARGET_DIR}"
  exit 0
fi

REMOTE_URLS=(
  "https://gitee.com/wangyi-fudan/llama.cpp.git"
  "https://github.com/ggml-org/llama.cpp.git"
)

for remote_url in "${REMOTE_URLS[@]}"; do
  echo "Trying: ${remote_url}"
  if git clone --depth 1 "${remote_url}" "${TARGET_DIR}"; then
    echo "Clone completed: ${TARGET_DIR}"
    exit 0
  fi
  echo "Clone failed: ${remote_url}" >&2
  rm -rf "${TARGET_DIR}"
done

echo "All clone attempts failed." >&2
exit 1
