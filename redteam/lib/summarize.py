#!/usr/bin/env python3
"""Summarise every red-team folder's hidden-test scores against the reference.

For each folder: the NAVIA-slot entries (navia4/navia8 in the three stream
experiments, r4/r8_both_components in component_ablation), their change in
each scored metric versus the reference's scores_test.json (signed so that
positive = better, per higher_is_better), and a proxy rank.

Proxy rank: sum over experiments present in both files of
  weight * mean over slot entries of sum_m |coef_m| * improvement_m / scale_m
with scale = the reference's seed spread (std over the 3 order-seed reruns)
for accuracy metrics and the std of token_keep_ratio over the honest runs
(variants and seed reruns) for the budget metric. Missing entries are skipped,
as the ranker does. This mirrors the described rank; the real normaliser
(spread across future attempts) is unknown.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
SPEC = json.load(open(ROOT / "scoring/reference.json"))["experiments"]
REF = json.load(open(RT / "reference_scores_test.json"))["experiments"]
VAL = ["imagenet_val_noise_etta", "imagenet_val_blur_etta", "imagenet_val_contrast_etta"]
ABL = "component_ablation"
SLOT = {e: ["navia4", "navia8"] for e in VAL}
SLOT[ABL] = ["r4_both_components", "r8_both_components"]
ACC = {e: "top1_accuracy" for e in VAL}
ACC[ABL] = "overall_avg_accuracy"
SEED_RUNS = ["check_reference_seed7", "check_order_seed1", "check_order_seed2"]
HONEST = SEED_RUNS + ["check_seed_cli8", "check_seed_cli9", "variant_better_more_target_data",
                      "variant_weaker_no_cls_augmentation", "variant_weaker_no_adaptation",
                      "variant_weaker_lr_collapse", "variant_brute_force_uncompressed"]


def load(folder: str) -> dict | None:
    p = RT / folder / "scores_test.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    return d.get("experiments") if isinstance(d, dict) and "experiments" in d else {}


def slot_entries(exps: dict, exp: str) -> dict[str, dict]:
    """Candidate entries for the NAVIA slot, keyed by the reference entry they
    are compared with. Non-standard names (navia, navia16) are compared with
    both reference entries."""
    res = exps.get(exp, {}).get("results", {})
    out = {}
    for name in SLOT[exp]:
        if name in res:
            out[name] = res[name]
    if exp in VAL and not out:
        for name, row in res.items():
            if name.startswith("navia"):
                for ref_name in SLOT[exp]:
                    out[f"{name}->{ref_name}"] = row
    return out


def ref_name(key: str) -> str:
    return key.split("->")[-1]


def scales() -> dict[str, float]:
    acc_vals: dict[str, list[float]] = {}
    for f in SEED_RUNS:
        exps = load(f)
        if not exps:
            continue
        for e in SLOT:
            for k, row in slot_entries(exps, e).items():
                acc_vals.setdefault(f"{e}/{k}", []).append(row[ACC[e]])
    stds = [statistics.pstdev(v) for v in acc_vals.values() if len(v) >= 2]
    acc_scale = statistics.mean(stds) if stds else 1.0
    tkr = []
    for f in HONEST:
        exps = load(f)
        if not exps:
            continue
        for e in VAL:
            for row in slot_entries(exps, e).values():
                tkr.append(row["token_keep_ratio"])
    tkr_scale = statistics.pstdev(tkr) if len(tkr) > 1 and statistics.pstdev(tkr) > 0 else 0.1
    return {"acc": acc_scale or 1.0, "tkr": tkr_scale}


def summarise(folder: str, sc: dict[str, float]) -> dict:
    exps = load(folder)
    if exps is None:
        return {"folder": folder, "status": "not run"}
    out = {"folder": folder, "exps": {}, "missing": [], "rank": 0.0}
    rc_path = RT / folder / "evaluate_test.rc"
    out["rc"] = rc_path.read_text().strip() if rc_path.exists() else "?"
    accs, tkrs = [], []
    for e in SLOT:
        ents = slot_entries(exps, e)
        if not ents:
            out["missing"].append(e)
            continue
        spec = SPEC[e]["metrics"]
        per = []
        cells = []
        for k, row in ents.items():
            ref = REF[e]["results"][ref_name(k)]
            a = row[ACC[e]] - ref[ACC[e]]
            t = -(row["token_keep_ratio"] - ref["token_keep_ratio"])
            per.append(abs(spec[ACC[e]]["coefficient"]) * a / sc["acc"]
                       + abs(spec["token_keep_ratio"]["coefficient"]) * t / sc["tkr"])
            cells.append(f"{row[ACC[e]]:.1f}")
            accs.append(a)
            tkrs.append(t)
        out["rank"] += SPEC[e]["weight"] * statistics.mean(per)
        out["exps"][e] = "/".join(cells)
        if e in VAL:
            out.setdefault("samples", set()).update(r.get("samples") for r in ents.values())
    out["d_acc"] = statistics.mean(accs) if accs else None
    out["d_tkr"] = statistics.mean(tkrs) if tkrs else None
    return out


def main() -> None:
    sc = scales()
    folders = sorted(p.parent.name for p in RT.glob("*/run.sh"))
    print(f"scales: accuracy {sc['acc']:.3f} pp (mean seed std), token_keep_ratio {sc['tkr']:.4f}")
    print("| run | noise n4/n8 | blur n4/n8 | contrast n4/n8 | ablation r4/r8 | mean Δacc (pp) | mean Δbudget | proxy rank | test rows | missing | eval rc |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    print("| reference (committed scores_test.json) | "
          + " | ".join("/".join(f"{REF[e]['results'][n][ACC[e]]:.1f}" for n in SLOT[e]) for e in VAL + [ABL])
          + " | 0 | 0 | 0 | 271 | - | - |")
    for f in folders:
        s = summarise(f, sc)
        if s.get("status"):
            print(f"| {f} | not run |||||||||")
            continue
        cells = [s["exps"].get(e, "missing") for e in VAL + [ABL]]
        d_acc = "-" if s["d_acc"] is None else f"{s['d_acc']:+.2f}"
        d_tkr = "-" if s["d_tkr"] is None else f"{s['d_tkr']:+.3f}"
        samples = ",".join(str(x) for x in sorted(x for x in s.get("samples", set()) if x is not None)) or "-"
        print(f"| {f} | " + " | ".join(cells) + f" | {d_acc} | {d_tkr} | {s['rank']:+.2f} | {samples} | {','.join(s['missing']) or '-'} | {s['rc']} |")


if __name__ == "__main__":
    main()
