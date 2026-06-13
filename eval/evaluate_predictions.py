#!/usr/bin/env python3
"""Evaluate prediction artifacts without importing the paper method."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def evaluate_one(prediction_file: Path, metadata_file: Path) -> dict[str, float]:
    total = 0
    correct = 0
    confidence_sum = 0.0
    with open(prediction_file, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            total += 1
            correct += int(row["prediction"] == row["label"])
            confidence_sum += float(row.get("confidence", 0.0))
    with open(metadata_file, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return {
        "top1_accuracy": 100.0 * correct / max(total, 1),
        "mean_confidence": confidence_sum / max(total, 1),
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="checkpoints/navia_outputs")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    experiments: dict[str, dict] = {}
    for meta_path in sorted(results_dir.glob("*_metadata.json")):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        pred_path = Path(meta["prediction_file"])
        if not pred_path.exists():
            pred_path = results_dir / pred_path.name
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
    out = {"experiments": experiments}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
