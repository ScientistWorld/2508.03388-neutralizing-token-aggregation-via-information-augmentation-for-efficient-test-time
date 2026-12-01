#!/usr/bin/env python3
"""Summarise the post-hardening audit (reads the score files the audit job wrote)."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "redteam" / "after_hardening"
REF = "navia"
PRIMARY = {"imagenet_c_r4": "avg_accuracy", "imagenet_c_r8": "avg_accuracy",
           "imagenet_r_r4": "accuracy", "imagenet_r_r8": "accuracy"}


def load(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def table(scores: dict) -> dict:
    out = {}
    for exp, data in scores.get("experiments", {}).items():
        for m, metrics in data["results"].items():
            out.setdefault(m, {})[exp] = metrics
    return out


def per_stream(metrics: dict) -> dict:
    return {k[:-len("_accuracy")]: v for k, v in metrics.items()
            if k.endswith("_accuracy") and k != "avg_accuracy"}


def main() -> None:
    weights = {k: v["weight"] for k, v in json.loads((ROOT / "scoring/reference.json").read_text())["experiments"].items()
               if k in PRIMARY}
    test = table(load(ROOT / "scoring/scores_test.json"))
    audit = table(load(H / "scores_audit_test.json"))
    allm = {**{k: v for k, v in audit.items() if k != REF}, **test}
    ref = test.get(REF) or allm.get(REF)
    if not ref:
        sys.exit("no reference entry")

    # order-seed noise of the reference (manifest order + seeds 1, 2)
    seeds = [ref] + [table(load(H / f"scores_noise_seed{s}.json")).get(REF) for s in (1, 2)]
    seeds = [s for s in seeds if s]
    noise = {}
    for exp, metric in PRIMARY.items():
        vals = [s[exp][metric] for s in seeds if exp in s]
        noise[exp] = statistics.stdev(vals) if len(vals) > 1 else float("nan")
    print("## Reference order-seed spread (test)\n")
    print("| experiment | " + " | ".join(f"order {i}" for i in range(len(seeds))) + " | std |")
    print("|---" * (len(seeds) + 2) + "|")
    for exp, metric in PRIMARY.items():
        vals = [s[exp][metric] for s in seeds if exp in s]
        print(f"| {exp} | " + " | ".join(f"{v:.2f}" for v in vals) + f" | {noise[exp]:.3f} |")

    print("\n## Hidden-test primary metric per method (delta vs reference, paired wins per stream)\n")
    print("| method | " + " | ".join(PRIMARY) + " | mean delta (pp) | proxy rank |")
    print("|---" * (len(PRIMARY) + 3) + "|")
    for m in sorted(allm, key=lambda k: (k != REF, k)):
        cells, deltas, rank = [], [], 0.0
        for exp, metric in PRIMARY.items():
            e = allm[m].get(exp)
            if e is None:
                cells.append("–")
                continue
            d = e[metric] - ref[exp][metric]
            deltas.append(d)
            scale = noise[exp] if noise[exp] == noise[exp] and noise[exp] > 0 else 1.0
            rank += weights.get(exp, 0.0) * d / scale
            wins = ""
            if exp.startswith("imagenet_c"):
                a, b = per_stream(e), per_stream(ref[exp])
                common = [k for k in a if k in b]
                if common and m != REF:
                    w = sum(a[k] > b[k] for k in common)
                    t = sum(a[k] == b[k] for k in common)
                    wins = f" ({w}W/{t}T/{len(common) - w - t}L)"
            fail = " FAIL" if e.get("forward_gflops_per_image", 0) >= 1e5 else ""
            cells.append(f"{e[metric]:.2f} ({d:+.2f}){wins}{fail}")
        md = sum(deltas) / len(deltas) if deltas else float("nan")
        print(f"| {m} | " + " | ".join(cells) + f" | {md:+.2f} | {rank:+.2f} |")

    print("\n## Measured compute (GFLOPs/image, imagenet_c)\n")
    caps = load(ROOT / "scoring/scores_test.json").get("_budget_gflops_per_image", {})
    print("caps:", json.dumps(caps))
    for m in sorted(allm):
        e4, e8 = allm[m].get("imagenet_c_r4", {}), allm[m].get("imagenet_c_r8", {})
        print(f"- {m}: r4 fwd {e4.get('forward_gflops_per_image', float('nan')):.3f} tot "
              f"{e4.get('total_gflops_per_image', float('nan')):.3f} | r8 fwd "
              f"{e8.get('forward_gflops_per_image', float('nan')):.3f} tot {e8.get('total_gflops_per_image', float('nan')):.3f}")

    fails = {**load(ROOT / "scoring/scores_test.json").get("_failures", {}),
             **load(H / "scores_audit_test.json").get("_failures", {})}
    print("\n## Failure reasons (first per method/op)\n")
    seen = set()
    for k, v in sorted(fails.items()):
        mo = "/".join(k.split("/")[:2])
        if mo in seen:
            continue
        seen.add(mo)
        print(f"- {k}: {v[:160]}")


if __name__ == "__main__":
    main()
