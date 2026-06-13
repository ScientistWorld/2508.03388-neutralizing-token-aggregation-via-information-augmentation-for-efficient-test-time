#!/usr/bin/env python3
"""Evaluate the held-out test slice of saved prediction artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SLICE_NAME = "test"
SLICE_PARITY = 1
ECE_BINS = 10
TRAIN_SCORES = Path("scoring/scores_train.json")


def selected_rows(prediction_file: Path) -> list[dict]:
    rows = []
    with open(prediction_file, "r", encoding="utf-8") as f:
        for index, line in enumerate(f):
            if index % 2 == SLICE_PARITY:
                rows.append(json.loads(line))
    return rows


def expected_calibration_error(rows: list[dict]) -> float:
    if not rows:
        return 0.0

    bins = [{"count": 0, "correct": 0.0, "confidence": 0.0} for _ in range(ECE_BINS)]
    for row in rows:
        confidence = max(0.0, min(1.0, float(row.get("confidence", 0.0))))
        bin_index = min(ECE_BINS - 1, int(confidence * ECE_BINS))
        bins[bin_index]["count"] += 1
        bins[bin_index]["correct"] += float(row["prediction"] == row["label"])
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


def evaluate_one(prediction_file: Path, metadata_file: Path) -> dict[str, float]:
    rows = selected_rows(prediction_file)
    total = len(rows)
    correct = sum(int(row["prediction"] == row["label"]) for row in rows)
    confidence_sum = sum(float(row.get("confidence", 0.0)) for row in rows)

    with open(metadata_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return {
        "top1_accuracy": 100.0 * correct / max(total, 1),
        "mean_confidence": confidence_sum / max(total, 1),
        "expected_calibration_error": expected_calibration_error(rows),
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


def expected_methods_from_train_scores() -> dict[str, list[str]]:
    if not TRAIN_SCORES.exists():
        return {}

    with open(TRAIN_SCORES, "r", encoding="utf-8") as f:
        scores = json.load(f)

    experiments = scores.get("experiments", scores)
    expected: dict[str, list[str]] = {}
    for exp_name, exp_data in experiments.items():
        if exp_name.startswith("_") or not isinstance(exp_data, dict):
            continue
        methods = exp_data.get("results", exp_data)
        if not isinstance(methods, dict):
            continue
        expected[exp_name] = [
            method_name
            for method_name in methods
            if not method_name.startswith("_")
        ]
    return expected


def align_to_train_methods(experiments: dict[str, dict]) -> dict[str, dict]:
    expected = expected_methods_from_train_scores()
    if not expected:
        return experiments

    aligned: dict[str, dict] = {}
    missing: list[str] = []
    for exp_name, method_names in expected.items():
        available = experiments.get(exp_name, {}).get("results", {})
        exp_results = {}
        for method_name in method_names:
            if method_name not in available:
                missing.append(f"{exp_name}.{method_name}")
            else:
                exp_results[method_name] = available[method_name]
        aligned[exp_name] = {"results": exp_results}

    if missing:
        missing_text = ", ".join(missing)
        raise SystemExit(f"test slice is missing train-scored methods: {missing_text}")
    return aligned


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
                    "overall_avg_accuracy": result["top1_accuracy"],
                }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump({"experiments": align_to_train_methods(experiments)}, f, indent=2)


if __name__ == "__main__":
    main()
