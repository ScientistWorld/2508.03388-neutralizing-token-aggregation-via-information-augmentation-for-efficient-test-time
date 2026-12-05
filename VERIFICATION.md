> **Superseded (iteration 11 hardening).** This note describes the earlier artifact-rescoring gym (Imagenette streams, `checkpoints/navia_outputs`). The current evaluator runs submissions online on hidden ImageNet-C/R streams under measured compute caps; see `HARDENING.md` and `briefing/evaluation.md`.

# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with completed GPU results, an artifact-based evaluator, train/test score slices, and `action.yaml` already set to `done`. The claimed milestone was justified: the implementation runs the paper's actual efficient test-time adaptation procedure at scaled benchmark size, and the reproduced scores show gains over matched efficiency-constrained baselines on multiple deterministic ImageNet-style shifts.

## Issues Found

- minor: Method-safe documentation had a few phrases that hinted at implementation details or read like temporary reproduction notes.
- minor: `reference.json` scored both per-dataset accuracies and their average for one paper-reference experiment, which could double-count the same benefit if that unreproduced paper table is later added to `scores.json`.
- minor: Local scaled reference experiments in `reference.json` were described as non-paper results but lacked explicit `notes` fields.
- minor: The top-level component-ablation scorer emitted fewer zero-coefficient diagnostic aliases than the train/test scorers.
- minor: Generated `jobs/` logs were ignored by `.gitignore` but still tracked in git.

## Fixes Applied

- Tightened method-agnostic wording in `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md`.
- Set the individual ImageNet-R/V2/Sketch coefficients to `0.0` while keeping `avg_accuracy` as the scored benefit and GFLOPs as the compute constraint.
- Added explicit `notes` fields to the local scaled benchmark experiments explaining that their values are verified local anchors, not paper-reported numbers.
- Aligned top-level component-ablation score fields with train/test outputs and regenerated `scoring/scores.json` from existing artifacts.
- Removed tracked generated `jobs/` logs from version control with `git rm --cached`; they remain ignored local artifacts.
- Verified all `scripts/download.sh` URLs return HTTP 200 with `curl -I -L --max-time 15`.
- Ran `bash scripts/evaluate.sh` and `python validate.py --compare`; all checks passed after the fixes.

## Final Judgment

The workspace is ready for gym use in both improve and from-scratch modes. Problem/solution separation is clean, evaluation reads saved artifacts without importing the method, train/test slices are wired correctly, scoring rewards scientific quantities rather than paper-value deviation, and download/setup scripts are portable. The milestone should remain `core_claim_plus` because the secondary ablation evidence is mixed and the full paper benchmark suite was not reproduced.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled Imagenette-backed deterministic shifts rather than the full ImageNet-C/R/V2/Sketch benchmark suite
