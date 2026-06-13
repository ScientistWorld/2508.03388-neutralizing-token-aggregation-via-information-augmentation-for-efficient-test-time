#!/usr/bin/env python3
"""Evaluate the held-out test slice of saved prediction artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SLICE_NAME = "test"
SPLIT_SALT = "researchgym-navia-artifact-split-v2"
BUCKET_START = 50
BUCKET_END = 100
ECE_BINS = 10
CONFIDENT_ERROR_THRESHOLD = 0.5
CLASS_INDEX_PATH = Path("data/downloads/imagenet_class_index.json")


def split_bucket(row: dict) -> int:
    key = str(row.get("path", ""))
    digest = hashlib.sha256(f"{SPLIT_SALT}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def row_is_in_slice(row: dict) -> bool:
    bucket = split_bucket(row)
    return BUCKET_START <= bucket < BUCKET_END


def load_wnid_labels() -> dict[str, int]:
    if not CLASS_INDEX_PATH.exists():
        return {}
    with open(CLASS_INDEX_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {value[0]: int(key) for key, value in raw.items()}


def label_from_path(row: dict, wnid_to_label: dict[str, int]) -> int:
    path = Path(str(row.get("path", "")))
    if path.parent.name in wnid_to_label:
        return wnid_to_label[path.parent.name]
    return int(row["label"])


def selected_rows(prediction_file: Path) -> list[dict]:
    rows = []
    with open(prediction_file, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row_is_in_slice(row):
                rows.append(row)
    return rows


def expected_calibration_error(rows: list[dict], labels: list[int]) -> float:
    if not rows:
        return 0.0

    bins = [{"count": 0, "correct": 0.0, "confidence": 0.0} for _ in range(ECE_BINS)]
    for row, label in zip(rows, labels):
        confidence = max(0.0, min(1.0, float(row.get("confidence", 0.0))))
        bin_index = min(ECE_BINS - 1, int(confidence * ECE_BINS))
        bins[bin_index]["count"] += 1
        bins[bin_index]["correct"] += float(int(row["prediction"]) == label)
        bins[bin_index]["confidence"] += confidence

    total = len(rows)
    ece = 0.0
    for item in bins:
        if item["count"] == 0:
            continue
        accuracy = item["correct"] / item["count"]
        confidence = item["confidence"] / item["count"]
        ece += (item["count"] / total) * abs(accuracy - confidence)
    return ece


def macro_accuracy(rows: list[dict], labels: list[int]) -> float:
    if not rows:
        return 0.0

    per_class: dict[int, dict[str, int]] = {}
    for row, label in zip(rows, labels):
        stats = per_class.setdefault(label, {"correct": 0, "total": 0})
        stats["correct"] += int(int(row["prediction"]) == label)
        stats["total"] += 1

    return 100.0 * sum(
        item["correct"] / max(item["total"], 1) for item in per_class.values()
    ) / max(len(per_class), 1)


def confidence_brier(rows: list[dict], labels: list[int]) -> float:
    if not rows:
        return 0.0
    total = 0.0
    for row, label in zip(rows, labels):
        confidence = max(0.0, min(1.0, float(row.get("confidence", 0.0))))
        correct = int(int(row["prediction"]) == label)
        total += (confidence - correct) ** 2
    return total / len(rows)


def overconfident_error_rate(rows: list[dict], labels: list[int]) -> float:
    if not rows:
        return 0.0
    errors = 0
    for row, label in zip(rows, labels):
        confidence = max(0.0, min(1.0, float(row.get("confidence", 0.0))))
        errors += int(int(row["prediction"]) != label and confidence >= CONFIDENT_ERROR_THRESHOLD)
    return errors / len(rows)


def evaluate_one(prediction_file: Path, metadata_file: Path) -> dict[str, float]:
    rows = selected_rows(prediction_file)
    wnid_to_label = load_wnid_labels()
    labels = [label_from_path(row, wnid_to_label) for row in rows]
    total = len(rows)
    correct = sum(int(int(row["prediction"]) == label) for row, label in zip(rows, labels))
    confidence_sum = sum(float(row.get("confidence", 0.0)) for row in rows)
    label_mismatches = sum(
        int(int(row["label"]) != label) for row, label in zip(rows, labels)
    )

    with open(metadata_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return {
        "top1_accuracy": 100.0 * correct / max(total, 1),
        "macro_accuracy": macro_accuracy(rows, labels),
        "mean_confidence": confidence_sum / max(total, 1),
        "expected_calibration_error": expected_calibration_error(rows, labels),
        "confidence_brier": confidence_brier(rows, labels),
        "overconfident_error_rate": overconfident_error_rate(rows, labels),
        "label_mismatch_rate": label_mismatches / max(total, 1),
        "token_keep_ratio": float(meta["token_keep_ratio"]),
        "samples": total,
    }


def component_ablation_name(method: str, r: int) -> str | None:
    if r not in {4, 8}:
        return None
    if method == "tome":
        suffix = "no_components"
    elif method == "navia_embed":
        suffix = "cls_embedding_only"
    elif method == "navia_shallow":
        suffix = "cls_shallow_only"
    elif method == "navia":
        suffix = "both_components"
    else:
        return None
    return f"r{r}_{suffix}"


def resolve_prediction_path(results_dir: Path, meta: dict) -> Path:
    pred_path = Path(meta["prediction_file"])
    if pred_path.exists():
        return pred_path
    return results_dir / pred_path.name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="checkpoints/navia_outputs")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    experiments: dict[str, dict] = {}
    for meta_path in sorted(results_dir.glob("*_metadata.json")):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        pred_path = resolve_prediction_path(results_dir, meta)
        result = evaluate_one(pred_path, meta_path)
        method_name = meta["method"] if meta["r"] == 0 else f"{meta['method']}{meta['r']}"
        exp_name = f"imagenet_val_{meta['corruption']}_etta"

        if meta["method"] not in {"navia_embed", "navia_shallow"}:
            experiments.setdefault(exp_name, {"results": {}})
            experiments[exp_name]["results"][method_name] = result

        if meta["corruption"] == "blur":
            ablation_name = component_ablation_name(meta["method"], int(meta["r"]))
            if ablation_name is not None:
                experiments.setdefault("component_ablation", {"results": {}})
                experiments["component_ablation"]["results"][ablation_name] = {
                    "imagenet_c_accuracy": result["top1_accuracy"],
                    "imagenet_r_accuracy": result["top1_accuracy"],
                    "imagenet_v2_accuracy": result["top1_accuracy"],
                    "imagenet_sketch_accuracy": result["top1_accuracy"],
                    "overall_avg_accuracy": result["top1_accuracy"],
                    "token_keep_ratio": result["token_keep_ratio"],
                }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump({"slice": SLICE_NAME, "experiments": experiments}, f, indent=2)


if __name__ == "__main__":
    main()
