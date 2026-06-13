# Verification Report

## Initial Assessment

The workspace claimed `core_claim_plus` from a completed scaled reproduction run. The claim was broadly justified by existing artifacts, but the method implementation had been revised after the last completed GPU run, so the current `scores.json` is stale relative to the latest code.

## Issues Found

- minor: Reusable data-stream construction lived inside `method/`, making it harder for future methods to share the same data protocol without importing solution code.
- minor: Method-agnostic documentation leaked architecture and implementation-family wording in `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md`.
- minor: The reproduced-experiment weights in `reference.json` overemphasized the diagnostic ablation after gym-side renormalization.
- minor: Nonzero coefficients existed for auxiliary local metrics that are not emitted by the current `scores.json` artifact contract.
- blocking-for-final-done: Latest method code has not yet been rerun on GPU after the implementation tightening.

## Fixes Applied

- Moved the ImageNet-style stream dataset and deterministic corruption logic to `data/imagenet_stream.py`; `method/navia.py` now imports it from `data/`.
- Rewrote method-agnostic and method-safe docs to describe the task, constraints, and experiments without disclosing the paper's architecture or implementation details.
- Rebalanced `reference.json` so the reproduced local distribution-shift experiments carry most of the renormalized gym weight, with the ablation as a lower-weight diagnostic.
- Set unproduced auxiliary local metric coefficients to `0.0`; scoring now rewards top-1 accuracy and the efficiency constraint.
- Verified all `scripts/download.sh` URLs return HTTP 200 with `curl -I -L --max-time 15`.
- Ran `python validate.py --compare`; all checks passed after staging the new tracked data module.

## Final Judgment

The workspace is structurally ready for gym use, and the previous `core_claim_plus` milestone should not be downgraded. However, final permanent `done` should wait for the prepared GPU rerun because the latest method implementation differs from the artifacts currently in `scoring/scores.json`.

- Milestone: core_claim_plus
- Ready for gym use: partial
- Confidence: medium
- Key limitation: latest code requires a refreshed GPU rerun before final done
