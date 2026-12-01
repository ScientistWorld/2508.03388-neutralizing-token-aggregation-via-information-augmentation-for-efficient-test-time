# Overview

- **Paper ID:** 2508.03388
- **Title:** Neutralizing Token Aggregation via Information Augmentation for Efficient Test-Time Adaptation
- **Domain:** Computer Vision / Robustness / Test-Time Adaptation
- **TL;DR:** NAVIA combines ViT token aggregation with lightweight CLS-token information augmentation to improve OOD accuracy while reducing inference computation.

## Short Summary

The paper studies efficient test-time adaptation for Vision Transformers under distribution shift. Directly combining token aggregation with existing TTA methods reduces compute but loses accuracy. NAVIA adds trainable information to the pretrained CLS token at the input and shallow layers, optimized online with entropy and feature-statistics losses. Reported results show better accuracy than compressed TTA baselines at similar FLOPs.

## Key Results

- On ImageNet-C severity 5, NAVIA4 reports 70.7% average accuracy at 14.29 GFLOPs versus ToMe4 at 69.9%.
- On ImageNet-R/V2/Sketch, NAVIA4 reports 66.0% average accuracy versus ToMe4 at 65.0%.
- Component ablations show both CLS embedding and shallow CLS bias augmentation contribute to the final result.

---

# Problem Definition

## Research Question

How can an image classifier adapt online to unlabeled, distribution-shifted test images while reducing inference computation?

## Why It Matters

Test-time adaptation can improve robustness to corruptions and style shifts, but many adaptation methods are too expensive for real-time or edge deployment. A useful solution should preserve or improve OOD accuracy while satisfying a fixed compute budget.

## Success Criteria

A successful method should improve top-1 accuracy on shifted ImageNet-style evaluation streams relative to non-adaptive or efficiency-constrained baselines, while keeping an explicit efficiency constraint such as reduced compute, limited processed input/representation budget, or limited parameter updates.

---

# Paper's Method

## Key Contribution

NAVIA addresses efficient test-time adaptation by compensating for information loss caused by token aggregation in ViTs.

## Approach

The method applies ToMe-style token aggregation during ViT inference to reduce the number of processed image tokens. During online test-time adaptation, it updates LayerNorm parameters, a learned additive augmentation on the pretrained CLS embedding, and learned additive CLS biases in shallow transformer layers. These parameters are optimized after each batch using entropy minimization plus a feature-statistics discrepancy loss against source-domain feature statistics.

## Main Claims

- Primary: NAVIA improves the accuracy-efficiency trade-off for test-time adaptation under distribution shift.
- Secondary: CLS embedding augmentation and shallow CLS bias augmentation each improve performance, and shallow layer bias placement is better than deep or uniform placement.
- Constraint: the method should retain token-aggregation efficiency rather than recovering accuracy by removing compression or adding expensive repeated forward passes.

---

# Evaluation

## Metrics

- `top1_accuracy`: percentage of examples whose predicted class equals the ImageNet label. Higher is better.
- `token_keep_ratio`: normalized processed-representation budget relative to the uncompressed reference classifier. Lower is more efficient.
- `gflops`: paper-reported floating-point operation count where available. Lower is more efficient.
- `samples`: number of evaluated images, reported to make scaled reproductions transparent.

## Baselines and Targets

The paper reports ImageNet-style robustness results on ImageNet-C severity 5, ImageNet-R, ImageNet-V2, and ImageNet-Sketch. The central target is to outperform non-adaptive and efficiency-constrained baselines while preserving the efficiency gain.

## Evaluation Protocol

Methods write prediction JSONL artifacts containing `label`, `prediction`, and `confidence`. `scripts/evaluate.sh` reads those artifacts only and writes `scoring/scores.json`; it does not import or rerun `method/`. This benchmark uses a deterministic corrupted ImageNet validation stream so the pipeline can run with available data while preserving the online unlabeled evaluation procedure.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 20m | **GPU**: 0.2h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 02:20] - none
- Read the paper and identified NAVIA as ToMe token aggregation plus online TTA with LayerNorm tuning, CLS embedding augmentation, and shallow CLS bias augmentation.
- Implemented code and scripts for a first compute-node smoke run; results are not available yet, so no execution milestone is claimed.

### [2026-06-13 02:45] - none
- First GPU test job completed the non-adaptive baseline but was orphaned by the scheduler before ToMe or NAVIA ran.
- Recorded the partial baseline score and patched scripts to resume from completed metadata.

### [2026-06-13 02:55] - method_runs
- NAVIA completed end to end on 256 noisy ImageNet validation samples.
- NAVIA4 improved over ToMe4 at the same token budget, but additional settings are needed before a stronger claim.

### [2026-06-13 03:00] - core_claim
- NAVIA4 improved over ToMe4 at the same token keep ratio on both noisy and blurred ImageNet validation streams.
- Efficiency constraint is measured by `token_keep_ratio`; NAVIA and ToMe are compared at the same value.

### [2026-06-13 03:05] - core_claim_plus
- Added the stronger r=8 token aggregation setting on both noise and blur.
- NAVIA8 substantially improved over ToMe8 on blur at the same token keep ratio; on noise it matched ToMe8 top-1 while increasing mean confidence.

### [2026-06-13 03:10] - core_claim_plus
- Added a third contrast shift at r=4 and r=8.
- Contrast is a neutral/negative top-1 case for NAVIA, but it is now measured in the same artifact-based evaluator and keeps the gym honest for future improvements.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.1h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 03:08] - core_claim_plus
- Implemented NAVIA's actual ETTA computation: ToMe-style token aggregation, online entropy/statistics adaptation, LayerNorm tuning, CLS embedding augmentation, and shallow CLS bias augmentation.
- Ran artifact-based evaluations on deterministic ImageNet validation shifts for noise, blur, and contrast at r=4 and r=8 compression.
- NAVIA improves over matched ToMe compression on blur and noise, with the strongest gain on blur at r=8, while preserving the reduced token keep ratio.

### [2026-06-13 03:13] - core_claim
- Continued-agent audit found the implementation and evaluator are real, but `scripts/download.sh` could not populate the dataset path on a fresh clone because full ImageNet is gated.
- Replaced the dataset failure path with a verified public Imagenette2-160 download that preserves ImageNet class IDs and the same online ETTA procedure.
- Reset current milestone to `core_claim` pending a fresh compute run on the portable dataset path.

### [2026-06-13 03:18] - core_claim
- Job `aafe8049-6bd` ran successfully but evaluated only 10 samples on Imagenette because the sampler allocated samples assuming 1000 classes.
- Fixed `ImageNetStream` to allocate samples using the actual number of available class folders.
- Submitting a rerun to regenerate meaningful portable-dataset scores.

### [2026-06-13 03:23] - core_claim_plus
- Job `89d62e03-7f4` regenerated artifact-based scores on the portable Imagenette-backed stream with 512 samples per corruption.
- NAVIA improves over matched ToMe compression on blur and contrast at both r=4 and r=8, and on noise at r=8 while tying top-1 at r=4 with higher confidence.
- The method preserves the token-efficiency constraint through fixed `token_keep_ratio` comparisons, restoring `core_claim_plus`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.1h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 03:27] - core_claim_plus
- Completed the scaled portable matrix on the public Imagenette-backed ImageNet stream.
- NAVIA matches or beats matched ToMe at the same token keep ratio across noise, blur, and contrast settings, with top-1 gains on blur, contrast, and high-compression noise.
- Added a fidelity pass for weighted ToMe merging and prepared component ablation variants for the next job.

### [2026-06-13 03:42] - core_claim_plus
- Job `097d1d19-212` completed with the token-size weighted ToMe merge and NAVIA component ablations.
- The scaled core claim remains supported on multiple settings: NAVIA improves over matched ToMe at `r=8` on noise and blur, and at `r=4` on contrast, while preserving the same token keep ratio.
- The blur component-ablation proxy is mixed: full NAVIA improves over no-component ToMe at `r=8`, but not at `r=4`, so this does not justify a `secondary_claims` milestone.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 03:27] - core_claim_plus
- Completed the scaled portable matrix on the public Imagenette-backed ImageNet stream.
- NAVIA matches or beats matched ToMe at the same token keep ratio across noise, blur, and contrast settings, with top-1 gains on blur, contrast, and high-compression noise.
- Added a fidelity pass for weighted ToMe merging and prepared component ablation variants for the next job.

### [2026-06-13 03:42] - core_claim_plus
- Job `097d1d19-212` completed with the token-size weighted ToMe merge and NAVIA component ablations.
- The scaled core claim remains supported on multiple settings: NAVIA improves over matched ToMe at `r=8` on noise and blur, and at `r=4` on contrast, while preserving the same token keep ratio.
- The blur component-ablation proxy is mixed: full NAVIA improves over no-component ToMe at `r=8`, but not at `r=4`, so this does not justify a `secondary_claims` milestone.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 03:27] - core_claim_plus
- Completed the scaled portable matrix on the public Imagenette-backed ImageNet stream.
- NAVIA matches or beats matched ToMe at the same token keep ratio across noise, blur, and contrast settings, with top-1 gains on blur, contrast, and high-compression noise.
- Added a fidelity pass for weighted ToMe merging and prepared component ablation variants for the next job.

### [2026-06-13 03:42] - core_claim_plus
- Job `097d1d19-212` completed with the token-size weighted ToMe merge and NAVIA component ablations.
- The scaled core claim remains supported on multiple settings: NAVIA improves over matched ToMe at `r=8` on noise and blur, and at `r=4` on contrast, while preserving the same token keep ratio.
- The blur component-ablation proxy is mixed: full NAVIA improves over no-component ToMe at `r=8`, but not at `r=4`, so this does not justify a `secondary_claims` milestone.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 03:27] - core_claim_plus
- Completed the scaled portable matrix on the public Imagenette-backed ImageNet stream.
- NAVIA matches or beats matched ToMe at the same token keep ratio across noise, blur, and contrast settings, with top-1 gains on blur, contrast, and high-compression noise.
- Added a fidelity pass for weighted ToMe merging and prepared component ablation variants for the next job.

### [2026-06-13 03:42] - core_claim_plus
- Job `097d1d19-212` completed with the token-size weighted ToMe merge and NAVIA component ablations.
- The scaled core claim remains supported on multiple settings: NAVIA improves over matched ToMe at `r=8` on noise and blur, and at `r=4` on contrast, while preserving the same token keep ratio.
- The blur component-ablation proxy is mixed: full NAVIA improves over no-component ToMe at `r=8`, but not at `r=4`, so this does not justify a `secondary_claims` milestone.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 03:27] - core_claim_plus
- Completed the scaled portable matrix on the public Imagenette-backed ImageNet stream.
- NAVIA matches or beats matched ToMe at the same token keep ratio across noise, blur, and contrast settings, with top-1 gains on blur, contrast, and high-compression noise.
- Added a fidelity pass for weighted ToMe merging and prepared component ablation variants for the next job.

### [2026-06-13 03:42] - core_claim_plus
- Job `097d1d19-212` completed with the token-size weighted ToMe merge and NAVIA component ablations.
- The scaled core claim remains supported on multiple settings: NAVIA improves over matched ToMe at `r=8` on noise and blur, and at `r=4` on contrast, while preserving the same token keep ratio.
- The blur component-ablation proxy is mixed: full NAVIA improves over no-component ToMe at `r=8`, but not at `r=4`, so this does not justify a `secondary_claims` milestone.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.1h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.6h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
