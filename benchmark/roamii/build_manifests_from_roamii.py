#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from prompts import PROMPT_SYSTEM, PROMPT_USER, PROMPT_VERSION


AREAS = [
    "西园寺",
    "苏州昆山市亭林园",
    "南京大学苏州校区",
    "白马涧生态园",
    "东山景区-紫金庵",
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build portable Roamii benchmark manifests")
    parser.add_argument(
        "--roamii-root",
        type=Path,
        default=Path("/data1/student/ztr/museum2/roamii"),
        help="Path to the source roamii repo",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "manifests",
        help="Manifest output directory",
    )
    return parser.parse_args()


def build_reference_metrics(roamii_root: Path) -> dict[str, dict]:
    output_root = roamii_root / "output" / "benchmark_v4"
    metrics_by_area: dict[str, dict] = {}
    for area_name in [*AREAS, "merged_all"]:
        summary = load_json(output_root / area_name / "benchmark_summary.json")
        metrics_by_area[area_name] = summary["metrics"]
    return metrics_by_area


def build_area_counts(split_info: dict) -> dict[str, dict[str, int]]:
    area_counts: dict[str, dict[str, int]] = {area: {"train": 0, "test": 0} for area in AREAS}
    for item in split_info["train_images"]:
        area_counts[item["area"]]["train"] += 1
    for item in split_info["test_images"]:
        area_counts[item["area"]]["test"] += 1
    area_counts["merged_all"] = {
        "train": split_info["train_count"],
        "test": split_info["test_count"],
    }
    return area_counts


def build_manifest(roamii_root: Path) -> dict:
    split_info = load_json(roamii_root / "data" / "benchmark" / "merged_all" / "dataset_split.json")
    result = load_json(roamii_root / "output" / "benchmark_v4" / "merged_all" / "benchmark_result.json")

    image_meta: dict[str, dict] = {}
    for item in split_info["train_images"]:
        image_meta[item["filename"]] = item
    for item in split_info["test_images"]:
        image_meta[item["filename"]] = item

    gt_map = {item["test_filename"]: item for item in split_info["ground_truth"]}
    items = []
    for index, detail in enumerate(result["details"]):
        query_filename = detail["test_filename"]
        candidate_filename = detail["top1_filename"]
        query_meta = image_meta[query_filename]
        candidate_meta = image_meta[candidate_filename] if candidate_filename else None
        gt_info = gt_map[query_filename]
        items.append(
            {
                "index": index,
                "area_name": query_meta["area"],
                "query_filename": query_filename,
                "query_image": f"images/{query_filename}",
                "query_spot": query_meta["spot"],
                "candidate_filename": candidate_filename,
                "candidate_image": f"images/{candidate_filename}" if candidate_filename else None,
                "candidate_spot": candidate_meta["spot"] if candidate_meta else None,
                "candidate_in_gt": bool(detail.get("in_gt", False)),
                "gt_filenames": list(gt_info["gt_filenames"]),
                "distance": detail.get("distance"),
                "score": detail.get("score"),
            }
        )

    manifest = {
        "benchmark_name": "roamii_merged_all_dinov3_top1_v4",
        "benchmark_scope": (
            "Frozen DINOv3-large FAISS top-1 candidates from roamii, evaluated by the v4 scenic-pair prompt. "
            "This benchmark reproduces the M3 VLM verification phase for deployment testing."
        ),
        "dataset_root_hint": "/share/shared_datasets/roamii-benchmark-frozen/merged_all",
        "dataset_layout": {
            "image_subdir": "images",
            "dataset_index": "dataset_index.json",
        },
        "dataset_note": (
            "The shared dataset contains the frozen benchmark image subset needed by this manifest. "
            "It is not the full roamii training corpus."
        ),
        "prompt": {
            "version": PROMPT_VERSION,
            "system": PROMPT_SYSTEM,
            "user": PROMPT_USER,
            "max_new_tokens": 50,
            "max_image_dim": 1024,
        },
        "metrics": {
            "miss_rate": "1 - TP / N",
            "fp_rate": "FP / N",
            "definitions": {
                "TP": "model answered Yes and the frozen top-1 candidate is in ground truth",
                "FP": "model answered Yes but the frozen top-1 candidate is not in ground truth",
                "N": "number of test queries",
            },
        },
        "retrieval": {
            "extractor": "DINOv3-large",
            "index": "FAISS L2 top-1",
            "source_result": "roamii/output/benchmark_v4/merged_all/benchmark_result.json",
            "source_doc": "roamii/docs/benchmark_experiments.md",
        },
        "area_counts": build_area_counts(split_info),
        "reference_metrics_by_area": build_reference_metrics(roamii_root),
        "items": items,
    }
    return manifest


def build_smoke_manifest(full_manifest: dict) -> dict:
    positives = [item for item in full_manifest["items"] if item["candidate_in_gt"]]
    negatives = [item for item in full_manifest["items"] if not item["candidate_in_gt"]]
    selected = positives[:8] + negatives[:8]
    smoke_manifest = dict(full_manifest)
    smoke_manifest["benchmark_name"] = "roamii_merged_all_dinov3_top1_v4_smoke16"
    smoke_manifest["dataset_note"] = full_manifest["dataset_note"]
    smoke_manifest["selection_strategy"] = "First 8 positive top-1 pairs + first 8 negative top-1 pairs"
    smoke_manifest["reference_metrics_by_area"] = {}
    smoke_manifest["items"] = selected
    return smoke_manifest


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    full_manifest = build_manifest(args.roamii_root)
    smoke_manifest = build_smoke_manifest(full_manifest)

    full_path = args.output_dir / "merged_all_dinov3_top1_v4.json"
    smoke_path = args.output_dir / "merged_all_dinov3_top1_v4_smoke16.json"
    full_path.write_text(json.dumps(full_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    smoke_path.write_text(json.dumps(smoke_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {full_path}")
    print(f"Wrote {smoke_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

