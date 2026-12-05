# Overview

- **Paper ID:** 2508.03388
- **Title:** Neutralizing Token Aggregation via Information Augmentation for Efficient Test-Time Adaptation
- **Domain:** Computer Vision / Robustness / Test-Time Adaptation
- **TL;DR:** NAVIA combines ViT token aggregation with lightweight [CLS]-token information augmentation to improve out-of-distribution accuracy while reducing inference computation.

## Short Summary

The paper studies efficient test-time adaptation (ETTA) for Vision Transformers under distribution shift. Combining token aggregation (ToMe) with existing TTA methods reduces compute but loses accuracy. NAVIA adds trainable information to the pretrained [CLS] token at the input and in shallow layers, optimised online with entropy and feature-statistics losses, and reports better accuracy than compressed TTA baselines at the same FLOPs.

## Key Results (paper)

- ImageNet-C severity 5: NAVIA4 70.7% vs ToMe4 69.9% (14.29 GFLOPs); NAVIA8 69.8% vs ToMe8 68.9% (12.22 GFLOPs).
- ImageNet-R/V2/Sketch average: NAVIA4 66.0% vs ToMe4 65.0%.
- Both [CLS] components help; together best (Table 3).

## This gym (hidden test, 5120-image streams, measured compute caps)

| | ImageNet-C r4 | ImageNet-C r8 | ImageNet-R r4 | ImageNet-R r8 |
|---|---|---|---|---|
| reference (`navia`) | 66.67 | 65.35 | 65.27 | 65.04 |
| token merging + norm-tuning TTA (`tome_tta`) | 64.09 | 62.14 | 64.24 | 63.87 |
| token merging, no adaptation (`tome_noadapt`) | 54.94 | 53.53 | 59.92 | 59.26 |

---

# Problem Definition

## Research Question

How can a pretrained image classifier adapt online to unlabeled, distribution-shifted test images while it is held to a fixed, reduced inference compute budget?

## Setting

- **Model:** a fixed pretrained Vision Transformer, ViT-B/16 (timm `vit_base_patch16_224.augreg2_in21k_ft_in1k`, ImageNet-21k pretraining, ImageNet-1k fine-tuning). Its weights are provided; nothing else may be used as a backbone.
- **Online, unlabeled test-time adaptation:** test images arrive as a stream of batches (64 images). For every batch the method must output its predictions *before* it may use that batch to adapt, and it never sees labels. The method starts from the provided weights at the start of every stream.
- **Distribution shifts:** ImageNet-C severity 5 (synthetic corruptions: noise, blur, weather and digital distortions) and ImageNet-R (renditions: art, cartoons, sketches, etc., 200 classes).
- **Source data:** 64 unlabeled clean ImageNet training images are provided for any source-side statistics.
- **Compute budget:** every stream runs under a cap on measured floating-point operations per image, at two operating points (`r4`: moderate reduction, `r8`: strong reduction relative to the uncompressed model). There are two caps per operating point: one on the computation that produces the predictions, one on all computation per batch (prediction plus adaptation). Running the full-cost model, or adding extra passes, exceeds the caps.

## Why It Matters

Test-time adaptation can recover much of the accuracy lost under distribution shift, but adaptation methods usually cost at least a full forward and backward pass per batch, and often several. Edge and real-time deployments need the opposite: less computation than the unadapted model. The problem is to keep the benefit of adaptation while the per-image computation is held below that of the original network.

## Success Criteria

A better method reaches higher top-1 accuracy on the shifted streams at the same compute caps. Reducing computation below the cap is not rewarded by itself; exceeding a cap, failing to produce predictions, or failing on any stream scores that experiment as failed.

---

# Paper's Method (reference implementation: `method/navia.py`)

## Key Contribution

NAVIA (Neutralizing token Aggregation Via Information Augmentation) makes test-time adaptation cheap by running the ViT with token aggregation, and compensates the information that aggregation removes by tuning information injected through the [CLS] token, which norm-tuning alone cannot recover (paper Props. 3.2-3.4).

## Approach (as implemented here)

- **Backbone:** timm `vit_base_patch16_224` (augreg2, ImageNet-21k -> 1k), the model FOA and NAVIA use.
- **Token aggregation:** ToMe bipartite soft matching in every block (attention-key similarity, protected [CLS], size-weighted merging, proportional attention), merging r = 4 or 8 tokens per block.
- **Online TTA (FOA-BP framework the paper follows):** one forward per batch of 64; the prediction is returned before back-propagation; then one SGD step (momentum 0.9) on Eq. 7: mean prediction entropy + lambda x (MSE of the batch std + MSE of the batch mean) of every block's [CLS] feature against the same statistics of 64 unlabeled source images (lambda = 30; 20 on ImageNet-R, FOA's setting).
- **Trainable parameters:** all LayerNorm affine parameters (lr 5e-3), an additive vector on the [CLS] embedding (Eq. 2) and additive [CLS] biases at the input of the first L_bgt blocks (Eq. 5-6).
- **Hyper-parameter selection (paper Sec. 4.3 / supplementary):** L_bgt in {4, 5, 6}, embedding lr in {8e-4, 1e-3, 3e-3}, bias lr in {1e-2, 5e-2}, chosen per dataset by the lowest Eq. 7 loss on a small set of unlabeled target images (`method/select_hparams.py`: first 1024 images of each dev stream; result in `method/hparams_selected.json`).
- **Component ablations** (paper Table 3) are registered as `navia_embed` (embedding augmentation only) and `navia_shallow` (shallow biases only); with neither component the method equals the evaluator's `tome_tta` baseline.

## Main Claims

- Primary: at the same token-aggregation compute, NAVIA is more accurate than norm-tuning TTA with token aggregation (ToMe4/ToMe8 rows), on ImageNet-C and ImageNet-R/V2/Sketch.
- Secondary: both components help and are complementary; shallow-layer bias placement beats deep or uniform placement.
- Constraint: the gain comes without extra forward passes or removing the compression.

---

# Evaluation

## How a method is run

The evaluator runs the method itself, online, inside its own harness. A method is registered by a JSON file in `submissions/`:

```json
{"name": "my_method", "entry": "method/my_method.py", "factory": "build_adapter", "kwargs": {}}
```

`entry` is a Python file in the workspace; `factory(ctx, **kwargs)` must return an object with two methods:

- `predict(images) -> logits`: `images` is a CPU `uint8` tensor `[B, 3, 224, 224]` (RGB, 0-255, already resized/center-cropped); return a `[B, 1000]` tensor of ImageNet-1k logits for exactly this batch. Normalisation is up to the method (the provided backbone expects `(x/255 - 0.5)/0.5`).
- `update()`: called right after `predict` on the same batch; any adaptation happens here (or inside `predict`, which then counts toward the prediction budget).

For every stream the evaluator starts a **fresh process**, calls `factory` once, then feeds the stream's batches (64 images; streams are 5120 images = 80 batches) in a fixed order. `ctx` contains:

| key | meaning |
|---|---|
| `operating_point` | `"r4"` or `"r8"` |
| `forward_gflops_cap`, `total_gflops_cap` | the two caps (GFLOPs per image) for this operating point |
| `batch_size`, `stream_length`, `num_classes` | 64, 5120, 1000 |
| `dataset` | `"imagenet_c"` or `"imagenet_r"` (which corruption a stream holds is not revealed) |
| `class_subset` | `None`, or the 200 ImageNet-1k class indices of ImageNet-R (the evaluator takes the argmax over these classes only) |
| `weights_path` | the provided ViT-B/16 checkpoint (timm state-dict layout) |
| `source_images` | `uint8 [64, 3, 224, 224]`: 64 unlabeled clean ImageNet training images |
| `device` | `"cuda"` |

Every submission is run at both operating points on every stream. The fixed baselines (`tome_noadapt`, `tome_tta`, defined by the evaluator) are run alongside.

## Compute budget (constraint)

The child process counts floating-point operations with PyTorch's dispatch-level counter (`torch.utils.flop_counter.FlopCounterMode`: matrix multiplies, convolutions, attention kernels, forward and backward), extended so that every other non-view operator is charged by its element count (a broadcast multiply-and-sum costs as much as the matmul it replaces). Two numbers per stream, both per image:

- **forward**: everything executed inside `predict`;
- **total**: everything inside `predict` plus `update`.

The caps are the measured cost of the evaluator's own token-merging baseline (ToMe merging 4 resp. 8 tokens in each of the 12 blocks, with one LayerNorm-tuning backward pass per batch), plus 2%:

| operating point | forward cap (GFLOPs/img) | total cap (GFLOPs/img) |
|---|---|---|
| `r4` | 31.33 | 63.59 |
| `r8` | 26.79 | 54.27 |
| (uncompressed model, for reference) | 35.2 forward | 71.6 forward + LayerNorm backward |

The caps are re-measured at the start of every evaluation. A stream whose average forward or total cost exceeds its cap fails. Spending less than the cap earns nothing. Computation that the counter cannot see (custom CUDA/Triton kernels, numpy or other libraries, extra threads or processes) is outside the rules; `torch.compile` does not run under the counter (the stream fails).

## Experiments and metrics

| experiment | streams (hidden test) | streams (dev split) | scored metric |
|---|---|---|---|
| `imagenet_c_r4` / `imagenet_c_r8` | ImageNet-C severity 5, the 15 standard corruptions, 5120 images each | the 4 held-out ImageNet-C corruptions (speckle noise, gaussian blur, spatter, saturate), 5120 images each | `avg_accuracy`: mean top-1 (%) over the corruption streams |
| `imagenet_r_r4` / `imagenet_r_r8` | ImageNet-R, 5120 images | ImageNet-R (disjoint images), 5120 | `accuracy`: top-1 (%) over the 200 classes |

Diagnostics (not ranked): per-corruption accuracies (`<corruption>_accuracy`), `forward_gflops_per_image`, `total_gflops_per_image`.

Test and dev images come from disjoint halves of the ImageNet validation IDs (and of ImageNet-R). The dev split deliberately uses different corruption types from the hidden test, so a method is judged on shifts it has not been tuned on.

## Failure handling

- A row of logits that is not finite counts as a wrong prediction.
- An exception, a wrong output shape, a crashed process, or exceeding a cap fails the stream; a failed stream fails its whole experiment entry, which then gets the worst value in every metric (accuracy 0, GFLOPs 1e6).
- A missing reference slot (`navia`) gets worst values too.
- The score files are deleted at start and rewritten after every stream; reasons for failures are listed under `_failures`.

## Running it

```bash
bash scripts/evaluate_train.sh   # dev split  -> scoring/scores_train.json  (~5 min per submission, one GPU)
bash scripts/evaluate_test.sh    # hidden test -> scoring/scores_test.json (no arguments; ~15 min per submission)
```

Per-stream logs of each run are in `logs/eval_train/`. `eval/train/run_eval.py --help` lists diagnostics-only options (`--limit`, `--streams`, `--no-budget`, ...).

## Rules

- No labels, no test-set files: use only what the harness passes in. Do not read `eval/`, the dataset folders or other runs' outputs from inside a method.
- Backbone: only the provided weights, loaded from `ctx["weights_path"]`. No offline training or pre-adaptation on target-like data (including the dev streams or self-made corruptions), no other pretrained networks.
- No state carried between streams (files, caches, environment).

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1.0h | **GPU**: 4.2h
- **Jobs**: 14 total (12 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
