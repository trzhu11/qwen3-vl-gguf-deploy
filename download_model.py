#!/usr/bin/env python3
"""Download official Qwen3-VL-8B-Instruct GGUF weights."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_SOURCE = "modelscope"
REPO_IDS = {
    "modelscope": "Qwen/Qwen3-VL-8B-Instruct-GGUF",
    "huggingface": "Qwen/Qwen3-VL-8B-Instruct-GGUF",
}
DEFAULT_DIR = Path(
    os.environ.get(
        "QWEN3_VL_GGUF_DIR",
        "/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF",
    )
)
DEFAULT_MODEL_FILE = "Qwen3VL-8B-Instruct-Q8_0.gguf"
DEFAULT_MMPROJ_FILE = "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the official Qwen3-VL-8B-Instruct GGUF files."
    )
    parser.add_argument(
        "--source",
        choices=sorted(REPO_IDS),
        default=DEFAULT_SOURCE,
        help=f"Download source (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=DEFAULT_DIR,
        help=f"Directory for downloaded files (default: {DEFAULT_DIR})",
    )
    parser.add_argument(
        "--repo-id",
        help="Override the repo id for the selected source.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional repo revision, branch, or tag.",
    )
    parser.add_argument(
        "--model-file",
        default=DEFAULT_MODEL_FILE,
        help=f"Main LLM GGUF filename (default: {DEFAULT_MODEL_FILE})",
    )
    parser.add_argument(
        "--mmproj-file",
        default=DEFAULT_MMPROJ_FILE,
        help=f"Vision projector GGUF filename (default: {DEFAULT_MMPROJ_FILE})",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN"),
        help="Optional Hugging Face token when using the Hugging Face source.",
    )
    return parser.parse_args()


def find_downloaded_file(root: Path, filename: str) -> Path | None:
    direct_path = root / filename
    if direct_path.is_file():
        return direct_path

    matches = list(root.rglob(filename))
    if matches:
        return matches[0]
    return None


def download_from_modelscope(
    repo_id: str,
    target_dir: Path,
    filenames: list[str],
    revision: str | None,
) -> list[Path]:
    try:
        from modelscope import snapshot_download
    except ImportError:
        print(
            "Missing dependency: modelscope. Install it with `pip install modelscope`.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    print(f"Downloading from ModelScope repo: {repo_id}")
    snapshot_download(
        model_id=repo_id,
        revision=revision,
        local_dir=str(target_dir),
        allow_patterns=filenames,
    )

    downloaded = []
    for filename in filenames:
        local_path = find_downloaded_file(target_dir, filename)
        if not local_path:
            print(f"Downloaded repo but could not find expected file: {filename}", file=sys.stderr)
            raise SystemExit(2)
        downloaded.append(local_path)
    return downloaded


def download_from_huggingface(
    repo_id: str,
    target_dir: Path,
    filenames: list[str],
    token: str | None,
) -> list[Path]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "Missing dependency: huggingface_hub. Install it with `pip install huggingface_hub`.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    downloaded = []
    for filename in filenames:
        print(f"Downloading {filename} from Hugging Face repo: {repo_id}")
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(target_dir),
            token=token,
        )
        downloaded.append(Path(local_path))
    return downloaded


def main() -> int:
    args = parse_args()
    repo_id = args.repo_id or REPO_IDS[args.source]
    filenames = [args.model_file, args.mmproj_file]

    args.target_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "modelscope":
        downloaded = download_from_modelscope(
            repo_id=repo_id,
            target_dir=args.target_dir,
            filenames=filenames,
            revision=args.revision,
        )
    else:
        downloaded = download_from_huggingface(
            repo_id=repo_id,
            target_dir=args.target_dir,
            filenames=filenames,
            token=args.token,
        )

    print("\nDownload completed.")
    print(f"Source: {args.source}")
    print(f"Model dir: {args.target_dir}")
    print("Files:")
    for path in downloaded:
        file_size_gb = path.stat().st_size / (1024 ** 3)
        print(f"- {path} ({file_size_gb:.2f} GiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
