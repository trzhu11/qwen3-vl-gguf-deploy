#!/usr/bin/env python3
"""Smoke test for the official Qwen3-VL GGUF deployment."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL_BIN_DIR = SCRIPT_DIR / "llama.cpp" / "build" / "bin"
DEFAULT_DIR = Path(
    os.environ.get(
        "QWEN3_VL_GGUF_DIR",
        "/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF",
    )
)
DEFAULT_MODEL_FILE = "Qwen3VL-8B-Instruct-Q8_0.gguf"
DEFAULT_MMPROJ_FILE = "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"
DEFAULT_PROMPT = "Choose one word from blue, red, green: what is the dominant color of this image?"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a one-image smoke test through llama-mtmd-cli.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--model-file", default=DEFAULT_MODEL_FILE)
    parser.add_argument("--mmproj-file", default=DEFAULT_MMPROJ_FILE)
    parser.add_argument("--binary", help="Path to llama-mtmd-cli. Defaults to local build, PATH, or LLAMA_CPP_BIN_DIR.")
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--gpu-layers", type=int, default=999)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    return parser.parse_args()


def resolve_binary(explicit: str | None) -> str | None:
    if explicit:
        return explicit

    bin_dir = os.environ.get("LLAMA_CPP_BIN_DIR")
    if bin_dir:
        candidate = Path(bin_dir) / "llama-mtmd-cli"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    candidate = LOCAL_BIN_DIR / "llama-mtmd-cli"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)

    return shutil.which("llama-mtmd-cli")


def write_test_image(output_path: Path, width: int = 256, height: int = 256) -> None:
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    pixel = bytes((0, 0, 255))
    output_path.write_bytes(header + pixel * width * height)


def main() -> int:
    args = parse_args()
    binary = resolve_binary(args.binary)
    if not binary:
        print("Could not find llama-mtmd-cli. Build the local llama.cpp checkout or set --binary / LLAMA_CPP_BIN_DIR.", file=sys.stderr)
        return 1

    model_path = args.model_dir / args.model_file
    mmproj_path = args.model_dir / args.mmproj_file
    if not model_path.is_file():
        print(f"Model file not found: {model_path}", file=sys.stderr)
        return 1
    if not mmproj_path.is_file():
        print(f"mmproj file not found: {mmproj_path}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="qwen3_vl_smoke_") as tmpdir:
        image_path = Path(tmpdir) / "blue.ppm"
        write_test_image(image_path)
        command = [
            binary,
            "-m",
            str(model_path),
            "--mmproj",
            str(mmproj_path),
            "--image",
            str(image_path),
            "-p",
            args.prompt,
            "-c",
            str(args.ctx_size),
            "-ngl",
            str(args.gpu_layers),
            "-n",
            str(args.max_new_tokens),
            "--temp",
            "0.1",
        ]
        print("Running:")
        print(" ".join(command))
        result = subprocess.run(command, capture_output=True, text=True)

    if result.stdout:
        print("\nSTDOUT:\n")
        print(result.stdout)
    if result.stderr:
        print("\nSTDERR:\n", file=sys.stderr)
        print(result.stderr, file=sys.stderr)

    if result.returncode != 0:
        return result.returncode

    if "blue" not in result.stdout.lower():
        print("Smoke test completed, but output did not explicitly contain 'blue'.", file=sys.stderr)
        return 2

    print("Smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
