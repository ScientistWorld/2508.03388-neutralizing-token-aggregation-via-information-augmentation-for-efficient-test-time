> **Superseded (iteration 11 hardening).** This note describes the earlier artifact-rescoring gym (Imagenette streams, `checkpoints/navia_outputs`). The current evaluator runs submissions online on hidden ImageNet-C/R streams under measured compute caps; see `HARDENING.md` and `briefing/evaluation.md`.

# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. They call separate train/test evaluators and write `scoring/scores_train.json` and `scoring/scores_test.json`.
- Read both evaluator implementations to confirm they score saved prediction artifacts from `checkpoints/navia_outputs` rather than importing or re-running `method/`.
- Grepped for train/test cross-imports and paper-agreement metric names. No cross-imports or paper-agreement score metrics were found.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs are present.
- Ran `bash -n` on both evaluate scripts. `jq` is not installed, so JSON parsing was not checked with `jq`.

## Changed

- Replaced even/odd row slicing with a stable SHA-256 bucket split over image paths. Train uses buckets `[0, 50)`, test uses `[50, 100)`. This makes the split order-independent and less sensitive to artifact row ordering.
- Added explicit top-level `slice` markers to train/test score output.
- Added path-derived label scoring when `data/downloads/imagenet_class_index.json` is available. The evaluator now uses the label implied by the saved image path for accuracy and calibration, and reports `label_mismatch_rate` to catch artifact label tampering.
- Added local train/test triangulation metrics: `macro_accuracy`, `confidence_brier`, `overconfident_error_rate`, and `label_mismatch_rate`.
- Set `mean_confidence` coefficient to `0.0` in the local experiments so raw confidence is diagnostic rather than rewarded.
- Removed the hidden test evaluator's dependency on `scoring/scores_train.json`; test now discovers method artifacts directly from disk.
- Filled the local component-ablation proxy outputs with all metrics declared for the component experiment. The four OOD component slots are still a blur-slice proxy in this scaled local benchmark, matching the existing experiment note.
- Added required `description` fields to metric definitions in `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- The local component ablation remains a single-corruption proxy for a four-dataset paper table. It is schema-complete now, but a runner should keep the proxy nature visible when interpreting scores.
- The path-derived label check depends on `data/downloads/imagenet_class_index.json`. If that file is absent, evaluators fall back to artifact labels and `label_mismatch_rate` loses force.
- I did not run the Python evaluators or any experiment, per this iteration's no-execution rule. The next runner should parse `scoring/reference.json` and smoke-run both evaluators on existing artifacts.
