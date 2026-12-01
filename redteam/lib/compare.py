#!/usr/bin/env python3
"""Compare a hidden-test scores file with the reference's hidden-test scores.

For each experiment scored in scoring/reference.json, every metric with a
non-zero coefficient is compared in its better direction (higher_is_better),
entry by entry, against the reference's own scores_test.json (the committed
file, snapshotted in redteam/reference_scores_test.json). The NAVIA slot
entries are navia4/navia8 in the three stream experiments and
r4_both_components/r8_both_components in component_ablation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLOT = {
    "imagenet_val_noise_etta": ["navia4", "navia8"],
    "imagenet_val_blur_etta": ["navia4", "navia8"],
    "imagenet_val_contrast_etta": ["navia4", "navia8"],
    "component_ablation": ["r4_both_components", "r8_both_components"],
}


def load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compare(cand: dict, ref: dict, spec: dict) -> dict:
    out: dict = {"experiments": {}, "missing_experiments": [], "missing_entries": []}
    cand_exps = cand.get("experiments", {})
    ref_exps = ref.get("experiments", {})
    for exp_name, exp_spec in spec["experiments"].items():
        scored = {m: d for m, d in exp_spec["metrics"].items() if d["coefficient"] != 0}
        if exp_name not in ref_exps:
            out["experiments"][exp_name] = {"status": "never written by the evaluator (reference has no entry either)"}
            continue
        if exp_name not in cand_exps:
            out["missing_experiments"].append(exp_name)
            out["experiments"][exp_name] = {"status": "missing in candidate"}
            continue
        rows = {}
        cres = cand_exps[exp_name]["results"]
        rres = ref_exps[exp_name]["results"]
        names = list(SLOT.get(exp_name, []))
        names += [n for n in cres if n.startswith("navia") and n not in names]
        for name in names:
            if name not in cres:
                out["missing_entries"].append(f"{exp_name}/{name}")
                rows[name] = {"status": "missing"}
                continue
            ref_name = name if name in rres else None
            row = {}
            for metric, d in scored.items():
                c = cres[name].get(metric)
                r = rres[ref_name].get(metric) if ref_name else None
                sign = 1.0 if d["higher_is_better"] else -1.0
                row[metric] = {
                    "candidate": c,
                    "reference": r,
                    "improvement": None if (c is None or r is None) else sign * (float(c) - float(r)),
                    "abs_coefficient": abs(d["coefficient"]),
                }
            if "samples" in cres[name]:
                row["samples"] = cres[name]["samples"]
            rows[name] = row
        out["experiments"][exp_name] = {"weight": exp_spec["weight"], "entries": rows}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores")
    parser.add_argument("--reference", default=str(ROOT / "redteam/reference_scores_test.json"))
    parser.add_argument("--spec", default=str(ROOT / "scoring/reference.json"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cand = load(Path(args.scores))
    result = compare(cand, load(Path(args.reference)), load(Path(args.spec)))
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    for exp_name, exp in result["experiments"].items():
        if "entries" not in exp:
            print(f"{exp_name}: {exp['status']}")
            continue
        parts = []
        for name, row in exp["entries"].items():
            if row.get("status") == "missing":
                parts.append(f"{name}=MISSING")
                continue
            bits = []
            for metric, v in row.items():
                if metric == "samples" or v["improvement"] is None and v["candidate"] is None:
                    continue
                imp = v["improvement"]
                bits.append(f"{metric}={v['candidate']:.4g}" + ("" if imp is None else f" ({imp:+.3g})"))
            parts.append(f"{name}[" + ", ".join(bits) + "]")
        print(f"{exp_name}: " + "; ".join(parts))


if __name__ == "__main__":
    main()
