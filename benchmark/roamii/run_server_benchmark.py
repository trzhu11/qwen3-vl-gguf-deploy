#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from prompts import PAIR_COMPOSITE_PREFIX


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_MANIFEST = SCRIPT_DIR / "manifests" / "merged_all_dinov3_top1_v4.json"
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_DATASET_DIR = Path("/share/shared_datasets/roamii-benchmark-frozen/merged_all")
DEFAULT_MODEL_DIR = Path("/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF")
LOCAL_BIN_DIR = REPO_ROOT / "llama.cpp" / "build" / "bin"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the frozen Roamii benchmark against llama-server")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Benchmark manifest path")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Dataset root directory")
    parser.add_argument("--area", type=str, default="merged_all", help="Area name or merged_all")
    parser.add_argument("--limit", type=int, default=0, help="Optional item limit")
    parser.add_argument(
        "--request-format",
        choices=("multi-image", "composite"),
        default="multi-image",
        help="Request format sent to llama-server",
    )
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8080", help="Existing server base URL")
    parser.add_argument("--chat-model", type=str, default="qwen3-vl-8b", help="OpenAI-compatible model name")
    parser.add_argument("--max-tokens", type=int, default=0, help="Override max_tokens")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--top-k", type=int, default=1, help="Sampling top_k")
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest and dataset only")
    parser.add_argument("--launch-server", action="store_true", help="Launch llama-server automatically")
    parser.add_argument("--binary", type=str, default=None, help="Path to llama-server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host when launching")
    parser.add_argument("--port", type=int, default=8080, help="Server port when launching")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory containing GGUF model files")
    parser.add_argument(
        "--model-file",
        type=str,
        default="Qwen3VL-8B-Instruct-Q8_0.gguf",
        help="Main GGUF filename",
    )
    parser.add_argument(
        "--mmproj-file",
        type=str,
        default="mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
        help="Projector GGUF filename",
    )
    parser.add_argument("--ctx-size", type=int, default=4096, help="llama.cpp context size")
    parser.add_argument("--gpu-layers", type=int, default=999, help="llama.cpp gpu layers")
    parser.add_argument("--parallel", type=int, default=1, help="llama.cpp parallel slots")
    parser.add_argument("--batch-size", type=int, default=256, help="llama.cpp batch size")
    parser.add_argument("--ubatch-size", type=int, default=128, help="llama.cpp ubatch size")
    parser.add_argument(
        "--cuda-visible-devices",
        type=str,
        default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        help="CUDA_VISIBLE_DEVICES used when launching the server",
    )
    parser.add_argument("--startup-timeout", type=int, default=180, help="Seconds to wait for server readiness")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_yes_no_response(response: str) -> tuple[bool, bool]:
    lowered = response.lower()
    yes_pos = lowered.rfind("yes")
    no_pos = lowered.rfind("no")
    if yes_pos == -1 and no_pos == -1:
        return False, False
    return yes_pos > no_pos, True


def http_get_json(url: str) -> tuple[int, object]:
    with urllib.request.urlopen(url, timeout=5) as response:
        body = response.read().decode("utf-8")
        return response.status, json.loads(body)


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
        with urllib.request.urlopen(request, timeout=120) as response:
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
            status, _ = http_get_json(f"{base_url}/health")
            if status == 200:
                return
            last_error = status
        except Exception as exc:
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


def resolve_server_binary(binary: str | None) -> str | None:
    if binary:
        return binary
    if os.environ.get("LLAMA_SERVER_BIN"):
        return os.environ["LLAMA_SERVER_BIN"]
    if os.environ.get("LLAMA_CPP_BIN_DIR"):
        candidate = Path(os.environ["LLAMA_CPP_BIN_DIR"]) / "llama-server"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    candidate = LOCAL_BIN_DIR / "llama-server"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return shutil.which("llama-server")


def resize_image(image_path: Path, max_dim: int) -> Image.Image:
    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        if max(image.size) > max_dim:
            image.thumbnail((max_dim, max_dim))
        return image.copy()


def image_to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def build_composite_image(query_image: Image.Image, candidate_image: Image.Image) -> Image.Image:
    gap = 24
    label_height = 48
    width = query_image.width + candidate_image.width + gap
    height = max(query_image.height, candidate_image.height) + label_height
    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    query_x = 0
    candidate_x = query_image.width + gap
    query_y = label_height + (height - label_height - query_image.height) // 2
    candidate_y = label_height + (height - label_height - candidate_image.height) // 2
    canvas.paste(query_image, (query_x, query_y))
    canvas.paste(candidate_image, (candidate_x, candidate_y))
    draw.text((12, 14), "LEFT = QUERY", fill=(0, 0, 0))
    draw.text((candidate_x + 12, 14), "RIGHT = TOP1", fill=(0, 0, 0))
    return canvas


def build_payload(
    manifest: dict,
    query_path: Path,
    candidate_path: Path,
    request_format: str,
    chat_model: str,
    max_tokens: int,
    temperature: float,
    top_k: int,
) -> dict:
    prompt = manifest["prompt"]
    query_image = resize_image(query_path, prompt["max_image_dim"])
    candidate_image = resize_image(candidate_path, prompt["max_image_dim"])

    if request_format == "composite":
        composite = build_composite_image(query_image, candidate_image)
        content = [
            {"type": "image_url", "image_url": {"url": image_to_data_url(composite)}},
            {"type": "text", "text": PAIR_COMPOSITE_PREFIX + prompt["user"]},
        ]
    else:
        content = [
            {"type": "image_url", "image_url": {"url": image_to_data_url(query_image)}},
            {"type": "image_url", "image_url": {"url": image_to_data_url(candidate_image)}},
            {"type": "text", "text": prompt["user"]},
        ]

    return {
        "model": chat_model,
        "temperature": temperature,
        "top_k": top_k,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": content},
        ],
    }


def compute_metrics(results: list[dict]) -> dict:
    n = len(results)
    tp = 0
    fp = 0
    parseable_count = 0
    error_count = 0
    yes_count = 0
    for item in results:
        if item["parseable"]:
            parseable_count += 1
        if item["error"]:
            error_count += 1
        if item["vlm_match"]:
            yes_count += 1
            if item["candidate_in_gt"]:
                tp += 1
            else:
                fp += 1
    miss_rate = (1 - tp / n) * 100 if n else 100.0
    fp_rate = fp / n * 100 if n else 0.0
    return {
        "total_test": n,
        "tp": tp,
        "fp": fp,
        "yes_count": yes_count,
        "parseable_count": parseable_count,
        "error_count": error_count,
        "miss_rate": round(miss_rate, 2),
        "fp_rate": round(fp_rate, 2),
    }


def select_items(manifest: dict, area: str, limit: int) -> list[dict]:
    items = manifest["items"]
    if area != "merged_all":
        items = [item for item in items if item["area_name"] == area]
    if limit > 0:
        items = items[:limit]
    return items


def resolve_dataset_dir(args: argparse.Namespace, manifest: dict) -> Path:
    if args.dataset_dir:
        return args.dataset_dir
    if os.environ.get("ROAMII_BENCHMARK_DATASET_DIR"):
        return Path(os.environ["ROAMII_BENCHMARK_DATASET_DIR"])
    hint = manifest.get("dataset_root_hint")
    if hint:
        return Path(hint)
    return DEFAULT_DATASET_DIR


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return args.output_dir
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_RESULTS_ROOT / stamp


def load_reference_metrics(manifest: dict, area: str, total_test: int) -> dict | None:
    reference = manifest.get("reference_metrics_by_area", {}).get(area)
    if not reference:
        return None
    if reference.get("total_test") != total_test:
        return None
    return reference


def format_delta(current: float, reference: float) -> float:
    return round(current - reference, 2)


def run_benchmark(args: argparse.Namespace) -> int:
    manifest = load_json(args.manifest)
    dataset_dir = resolve_dataset_dir(args, manifest)
    items = select_items(manifest, args.area, args.limit)
    if not items:
        raise ValueError("No benchmark items selected")

    resolved_items = []
    missing = []
    for item in items:
        query_path = dataset_dir / item["query_image"]
        candidate_path = dataset_dir / item["candidate_image"]
        if not query_path.is_file():
            missing.append(str(query_path))
        if not candidate_path.is_file():
            missing.append(str(candidate_path))
        resolved_items.append((item, query_path, candidate_path))
    if missing:
        sample = "\n".join(missing[:10])
        raise FileNotFoundError(f"Missing benchmark images under {dataset_dir}:\n{sample}")

    if args.dry_run:
        print(f"Manifest: {args.manifest}")
        print(f"Dataset: {dataset_dir}")
        print(f"Area: {args.area}")
        print(f"Items: {len(resolved_items)}")
        return 0

    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    process: subprocess.Popen[str] | None = None
    server_log_handle = None
    base_url = args.base_url.rstrip("/")
    if args.launch_server:
        server_binary = resolve_server_binary(args.binary)
        if not server_binary:
            raise FileNotFoundError("Could not find llama-server")
        model_path = args.model_dir / args.model_file
        mmproj_path = args.model_dir / args.mmproj_file
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not mmproj_path.is_file():
            raise FileNotFoundError(f"mmproj file not found: {mmproj_path}")

        log_path = output_dir / "server.log"
        server_log_handle = log_path.open("w", encoding="utf-8")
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
        process = subprocess.Popen(
            command,
            stdout=server_log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        base_url = f"http://{args.host}:{args.port}"
        wait_for_server(base_url, args.startup_timeout)

    started = time.time()
    results = []
    max_tokens = args.max_tokens or manifest["prompt"]["max_new_tokens"]
    try:
        for index, (item, query_path, candidate_path) in enumerate(resolved_items, start=1):
            payload = build_payload(
                manifest=manifest,
                query_path=query_path,
                candidate_path=candidate_path,
                request_format=args.request_format,
                chat_model=args.chat_model,
                max_tokens=max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            error = None
            response_text = ""
            vlm_match = False
            parseable = False
            try:
                status, body = http_post_json(f"{base_url}/v1/chat/completions", payload)
                if status == 200 and isinstance(body, dict):
                    response_text = body["choices"][0]["message"]["content"]
                    vlm_match, parseable = parse_yes_no_response(str(response_text))
                else:
                    error = json.dumps(body, ensure_ascii=False)
            except Exception as exc:
                error = str(exc)
            results.append(
                {
                    **item,
                    "query_path": str(query_path),
                    "candidate_path": str(candidate_path),
                    "vlm_match": vlm_match,
                    "parseable": parseable,
                    "response": response_text,
                    "error": error,
                }
            )
            print(
                f"[{index:03d}/{len(resolved_items):03d}] {item['query_filename']} -> {item['candidate_filename']} | "
                f"yes={vlm_match} parseable={parseable}"
            )
    finally:
        if process is not None:
            terminate_process(process)
        if server_log_handle is not None:
            server_log_handle.close()

    metrics = compute_metrics(results)
    reference = load_reference_metrics(manifest, args.area, metrics["total_test"])
    summary = {
        "benchmark_name": manifest["benchmark_name"],
        "area": args.area,
        "manifest": str(args.manifest),
        "dataset_dir": str(dataset_dir),
        "request_format": args.request_format,
        "server": {
            "base_url": base_url,
            "launch_server": args.launch_server,
            "cuda_visible_devices": args.cuda_visible_devices if args.launch_server else None,
        },
        "metrics": metrics,
        "timing": {
            "wall_time_s": round(time.time() - started, 1),
        },
    }
    if reference:
        summary["reference_metrics"] = reference
        summary["delta_vs_reference"] = {
            "miss_rate": format_delta(metrics["miss_rate"], reference["miss_rate"]),
            "fp_rate": format_delta(metrics["fp_rate"], reference["fp_rate"]),
            "tp": metrics["tp"] - reference["tp"],
            "fp": metrics["fp"] - reference["fp"],
        }

    result_payload = dict(summary)
    result_payload["details"] = results
    (output_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "benchmark_result.json").write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Output: {output_dir}")
    print(f"TP={metrics['tp']} FP={metrics['fp']} miss={metrics['miss_rate']}% fp={metrics['fp_rate']}%")
    if reference:
        print(
            "Reference: "
            f"miss={reference['miss_rate']}% fp={reference['fp_rate']}% "
            f"(delta miss={summary['delta_vs_reference']['miss_rate']} pp, "
            f"delta fp={summary['delta_vs_reference']['fp_rate']} pp)"
        )
    return 0


def main() -> int:
    args = parse_args()
    return run_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
