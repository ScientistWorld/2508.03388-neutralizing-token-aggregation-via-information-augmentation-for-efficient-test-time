# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-05] - core_claim_plus (iteration 11, hardening)
- Rebuilt the gym: the evaluator runs submissions online on hidden ImageNet-C (15 corruptions, severity 5) and ImageNet-R streams under measured FLOP caps (ToMe r=4 / r=8 cost); failures and missing slots get worst values.
- Restored the paper's settings (timm ViT-B/16 augreg2, FOA-BP Eq. 7 on per-layer [CLS] features, SGD momentum 0.9, batch 64, paper's hyper-parameter selection) and the paper's ToMe-TTA baseline.
- Hidden test: NAVIA 66.67 / 65.35 (IN-C r4/r8), 65.27 / 65.04 (IN-R) vs ToMe-TTA 64.09 / 62.14 / 64.24 / 63.87; order-seed std <= 0.21. Component ablation: shallow biases carry the gain (embedding-only < both ~ shallow-only). Details in HARDENING.md.

### [2026-06-13 04:55] - core_claim_plus
- Completed final verifier pass for structure, scoring, train/test wiring, URL portability, and method-agnostic documentation.
- Tightened scoring documentation and local-reference notes; removed generated job logs from git tracking.
- `python validate.py --compare` passes; milestone remains `core_claim_plus`.

### [2026-06-13 03:27] - core_claim_plus
- Completed the scaled portable matrix on the public Imagenette-backed ImageNet stream.
- NAVIA matches or beats matched ToMe at the same token keep ratio across noise, blur, and contrast settings, with top-1 gains on blur, contrast, and high-compression noise.
- Added a fidelity pass for weighted ToMe merging and prepared component ablation variants for the next job.

### [2026-06-13 03:42] - core_claim_plus
- Job `097d1d19-212` completed with the token-size weighted ToMe merge and NAVIA component ablations.
- The scaled core claim remains supported on multiple settings: NAVIA improves over matched ToMe at `r=8` on noise and blur, and at `r=4` on contrast, while preserving the same token keep ratio.
- The blur component-ablation proxy is mixed: full NAVIA improves over no-component ToMe at `r=8`, but not at `r=4`, so this does not justify a `secondary_claims` milestone.

### [2026-06-13 04:18] - core_claim_plus
- Audited the implementation and tightened ToMe integration to use attention-key matching, in-block merging, and proportional attention.
- Updated `scripts/run.sh` to regenerate method artifacts before evaluation.
- Prepared a new GPU rerun; milestone remains based on the last completed reproduction until refreshed results return.

### [2026-06-13 04:35] - core_claim_plus
- Final verification cleaned problem/solution separation by moving the reusable stream loader into `data/`.
- Removed method leaks from from-scratch-facing documentation and rebalanced the scored local experiment weights.
- Static validation passes, but the latest method code still needs the prepared GPU rerun before permanent final sign-off.

### [2026-06-13 04:45] - core_claim_plus
- Job `c5d3990d-83b` completed successfully with the stricter in-block ToMe/NAVIA implementation.
- `python validate.py --compare` passes on the refreshed `scores.json`, `scores_train.json`, and `scores_test.json`.
- The scaled core claim remains supported: NAVIA improves over matched efficiency-constrained baselines on blur and contrast and preserves the fixed efficiency budget, while noise remains mixed at the highest compression setting.

## Stop Justification
- Completed at milestone `core_claim_plus`.
