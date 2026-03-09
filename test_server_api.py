#!/usr/bin/env python3
"""Start llama-server locally and verify the OpenAI-compatible multimodal API."""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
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
    parser = argparse.ArgumentParser(description="Run an end-to-end server API smoke test.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--model-file", default=DEFAULT_MODEL_FILE)
    parser.add_argument("--mmproj-file", default=DEFAULT_MMPROJ_FILE)
    parser.add_argument("--binary", help="Path to llama-server. Defaults to local build, PATH, or LLAMA_CPP_BIN_DIR.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--gpu-layers", type=int, default=999)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ubatch-size", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--startup-timeout", type=int, default=180)
    parser.add_argument("--cuda-visible-devices", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    return parser.parse_args()


def resolve_server_binary(explicit: str | None) -> str | None:
    if explicit:
        return explicit

    bin_dir = os.environ.get("LLAMA_CPP_BIN_DIR")
    if bin_dir:
        candidate = Path(bin_dir) / "llama-server"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    candidate = LOCAL_BIN_DIR / "llama-server"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)

    return shutil.which("llama-server")


def write_test_image(output_path: Path, width: int = 256, height: int = 256) -> None:
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    pixel = bytes((0, 0, 255))
    output_path.write_bytes(header + pixel * width * height)


def build_data_url(image_path: Path) -> str:
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/x-portable-pixmap;base64,{encoded}"


def http_get_json(url: str) -> tuple[int, object]:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            body = response.read().decode("utf-8")
            return response.status, json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = body
        return exc.code, parsed


def http_post_json(url: str, payload: dict) -> tuple[int, object]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer no-key",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read().decode("utf-8")
            return response.status, json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = body
        return exc.code, parsed


def wait_for_server(base_url: str, timeout_seconds: int) -> None:
    deadline = time.time() + timeout_seconds
    last_error: object | None = None
    while time.time() < deadline:
        try:
            status, body = http_get_json(f"{base_url}/health")
            if status == 200:
                return
            last_error = (status, body)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
        time.sleep(1)
    raise TimeoutError(f"Server did not become ready within {timeout_seconds}s. Last error: {last_error}")


def terminate_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def main() -> int:
    args = parse_args()
    server_binary = resolve_server_binary(args.binary)
    if not server_binary:
        print("Could not find llama-server. Build the local llama.cpp checkout or set --binary / LLAMA_CPP_BIN_DIR.", file=sys.stderr)
        return 1

    model_path = args.model_dir / args.model_file
    mmproj_path = args.model_dir / args.mmproj_file
    if not model_path.is_file():
        print(f"Model file not found: {model_path}", file=sys.stderr)
        return 1
    if not mmproj_path.is_file():
        print(f"mmproj file not found: {mmproj_path}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="qwen3_vl_server_smoke_") as tmpdir:
        image_path = Path(tmpdir) / "blue.ppm"
        write_test_image(image_path)
        image_url = build_data_url(image_path)

        command = [
            server_binary,
            "-m",
            str(model_path),
            "--mmproj",
            str(mmproj_path),
            "--host",
            args.host,
            "--port",
            str(args.port),
            "-c",
            str(args.ctx_size),
            "-ngl",
            str(args.gpu_layers),
            "-np",
            str(args.parallel),
            "-b",
            str(args.batch_size),
            "-ub",
            str(args.ubatch_size),
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

        print("Starting server:")
        print(" ".join(command))
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )

        try:
            wait_for_server(f"http://{args.host}:{args.port}", args.startup_timeout)
            payload = {
                "model": "qwen3-vl-8b",
                "temperature": 0.0,
                "top_k": 1,
                "max_tokens": args.max_new_tokens,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": args.prompt},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    }
                ],
            }
            status, body = http_post_json(f"http://{args.host}:{args.port}/v1/chat/completions", payload)
            print(f"HTTP status: {status}")
            print(json.dumps(body, ensure_ascii=False, indent=2))
            if status != 200:
                return 2

            content = body["choices"][0]["message"]["content"]
            if "blue" not in content.lower():
                print("Server API smoke test completed, but output did not explicitly contain 'blue'.", file=sys.stderr)
                return 3
            print("Server API smoke test passed.")
            return 0
        finally:
            terminate_process(process)
            output = process.stdout.read() if process.stdout else ""
            if output:
                print("\nSERVER LOG TAIL:\n")
                print(output[-12000:])


if __name__ == "__main__":
    raise SystemExit(main())
