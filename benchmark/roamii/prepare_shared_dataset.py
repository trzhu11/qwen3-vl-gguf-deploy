#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Materialize the frozen Roamii benchmark dataset under /share/shared_datasets")
    parser.add_argument(
        "--roamii-root",
        type=Path,
        default=Path("/data1/student/ztr/museum2/roamii"),
        help="Path to the source roamii repo",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=script_dir / "manifests" / "merged_all_dinov3_top1_v4.json",
        help="Benchmark manifest to materialize",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/share/shared_datasets/roamii-benchmark-frozen/merged_all"),
        help="Output dataset directory",
    )
    return parser.parse_args()


def build_source_map(roamii_root: Path) -> dict[str, str]:
    result = load_json(roamii_root / "output" / "benchmark_v4" / "merged_all" / "benchmark_result.json")
    source_map: dict[str, str] = {}
    for item in result["details"]:
        source_map[item["test_filename"]] = item["test_path"]
        if item.get("top1_filename") and item.get("top1_path"):
            source_map[item["top1_filename"]] = item["top1_path"]
    return source_map


def copy_images(manifest: dict, source_map: dict[str, str], output_dir: Path) -> dict:
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    filenames = set()
    for item in manifest["items"]:
        filenames.add(item["query_filename"])
        if item.get("candidate_filename"):
            filenames.add(item["candidate_filename"])

    copied = 0
    reused = 0
    missing: list[str] = []
    images = []

    for filename in sorted(filenames):
        src = source_map.get(filename)
        if not src or not Path(src).is_file():
            missing.append(filename)
            continue
        dst = images_dir / filename
        if dst.is_file() and dst.stat().st_size == Path(src).stat().st_size:
            reused += 1
        else:
            shutil.copy2(src, dst)
            copied += 1
        images.append(
            {
                "filename": filename,
                "relative_path": f"images/{filename}",
                "size_bytes": dst.stat().st_size,
            }
        )

    return {
        "images": images,
        "copied": copied,
        "reused": reused,
        "missing": missing,
    }


def main() -> int:
    args = parse_args()
    manifest = load_json(args.manifest)
    source_map = build_source_map(args.roamii_root)
    copy_report = copy_images(manifest, source_map, args.output_dir)
    if copy_report["missing"]:
        missing_text = ", ".join(copy_report["missing"][:10])
        raise FileNotFoundError(f"Missing source images: {missing_text}")

    dataset_index = {
        "benchmark_name": manifest["benchmark_name"],
        "dataset_dir": str(args.output_dir),
        "image_count": len(copy_report["images"]),
        "images": copy_report["images"],
        "manifest": str(args.manifest),
        "copied": copy_report["copied"],
        "reused": copy_report["reused"],
    }
    index_path = args.output_dir / "dataset_index.json"
    index_path.write_text(json.dumps(dataset_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    total_bytes = sum(item["size_bytes"] for item in copy_report["images"])
    print(f"Dataset ready: {args.output_dir}")
    print(f"Images: {len(copy_report['images'])}")
    print(f"Copied: {copy_report['copied']}, reused: {copy_report['reused']}")
    print(f"Size: {total_bytes / 1024 / 1024:.2f} MB")
    print(f"Index: {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

