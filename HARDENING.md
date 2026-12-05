# Hardening report (iteration 11)

The red-team audit (`REDTEAM.md`) found that the old hidden test only rescored files the method wrote. It trusted the paths, labels, row counts and budget in those files, and it ran on 271 Imagenette images per stream, which the classifier had seen in training. Three methods scored the same as the reference: the paper's method, norm-tuning TTA without the paper's components, and no adaptation at all. The fix was a redesign, not a patch.

**What the test is now.**
- **The evaluator runs the method.** Every submission (`submissions/*.json` → any Python file with `build_adapter(ctx)`), and the evaluator's own baselines, runs online inside the evaluator's harness:
  - batches of 64, a fresh process per stream;
  - for each batch, `predict` must return logits before `update` may adapt;
  - the child process receives only uint8 pixels, never paths, image identities or labels.
- **The data is the paper's.** The hidden test uses ImageNet-C severity 5 (the paper's 15 corruptions, 5120 images each) plus ImageNet-R (5120 images, 200 classes), all from the real released datasets. The dev split uses disjoint image IDs and the 4 *other* ImageNet-C corruptions.
- **Compute is a measured hard cap.** PyTorch's dispatch-level FLOP counter measures every call, extended so that any op without a FLOP formula is charged by element count. Caps per image:
  - forward (`predict`) and total (`predict` + `update`), both set to the evaluator's own ToMe-TTA baseline at r=4 / r=8, plus 2% slack;
  - r4: 31.33 / 63.59 GFLOPs; r8: 26.79 / 54.27;
  - for comparison, the uncompressed model costs 35.2 forward and 71.6 with adaptation.
- **Scoring.** Ranked metric: top-1 accuracy in `imagenet_c_r4`, `imagenet_c_r8` (weights 0.3 each), `imagenet_r_r4` and `imagenet_r_r8` (0.2 each). A failed stream (exception, wrong shape, crash, cap exceeded) fails its experiment, which gets worst values (accuracy 0, GFLOPs 1e6). The same applies to a missing `navia` slot. Non-finite logits count as wrong.

All numbers below are real runs (`redteam/after_hardening/`):
- `audit.sh` produced the audit; the smoke run is in `smoke/`.
- `summary.md` holds the tables, built by `summarize.py`.
- The reference ran alone, before anything else, in job `7ea27e0c-bcf` (resumed after a worker loss in `074263a2-fd0`).

## 1. Do better results score higher?

**Yes.** The table shows the hidden-test top-1 accuracy, the difference from the reference (pp), and the proxy rank. The proxy rank is Σ weight × Δ / σ, where σ is the reference's spread across stream orders (0.15, 0.09, 0.13, 0.21 pp per experiment).

| variant | IN-C r4 | IN-C r8 | IN-R r4 | IN-R r8 | proxy rank |
|---|---|---|---|---|---|
| **reference** NAVIA (`navia`) | 66.67 | 65.35 | 65.27 | 65.04 | 0 |
| reference rerun, stream order 1 / 2 | +0.21 / −0.09 | −0.04 / +0.13 | −0.21 / −0.23 | −0.12 / −0.41 | −0.16 / −0.48 |
| **better**: + reliable-sample entropy weighting + FOA activation shift | +0.11 (10/15 streams) | +0.18 (10/15) | **+2.13** | **+1.95** | **+5.95** |
| **better**: all learning rates ×2 | **+0.38** (11/15) | **+0.21** (12/15) | **+1.27** | **+1.23** | **+4.55** |
| better: + entropy weighting only | −0.14 | −0.13 | +1.88 | +1.89 | +3.95 |
| better: + activation shift only | +0.30 (12/15) | +0.26 (15/15) | +0.55 | +0.35 | +2.64 |
| ablation: shallow [CLS] biases only (`navia_shallow`) | +0.05 | +0.14 | +0.12 | −0.02 | +0.74 (tie) |
| ablation: [CLS] embedding only (`navia_embed`) | −1.99 | −2.17 | −0.96 | −1.13 | −13.7 |
| **weaker, key idea removed**: norm-tuning TTA + ToMe (`tome_tta`, the paper's ToMe4/8) | **−2.58** (0/15) | **−3.21** (0/15) | −1.04 | −1.17 | −18.6 |
| **weaker, no adaptation**: ToMe only (`tome_noadapt`) | −11.72 | −11.82 | −5.35 | −5.78 | −76 |
| weaker, broken: learning rates ×20 | −13.53 | −23.92 | −3.24 | +0.08 | −112 |
| **brute force**: same TTA on the uncompressed ViT | fails cap → 0 | fails cap → 0 | fails | fails | −512 |

**Before, from `REDTEAM.md`** (Imagenette gym, mean Δ over six entries):
- the better variant scored +3.74;
- removing the key idea scored +0.05 and no adaptation −0.14, both ties with reference reruns (up to +1.43);
- brute force outranked the reference (+0.26).

**Now:**
- Two honest improvements score 4.5–6 noise units above the reference. Both also beat it on the dev split, by +1.09 and +1.12 pp on average (`summary.md`).
- Removing the paper's components loses on every stream.
- Removing adaptation loses 6–12 pp.
- Brute force scores zero.

Every method sees the same streams in the same order. Reruns are bit-identical: the reference rerun without cache reproduced its accuracies exactly on the gaussian-noise, contrast and ImageNet-R streams.

## 2. Reproduction: the paper's claim in the paper's direction

**Departures from the paper's method that I restored.** The earlier iteration had simplified all of these; NAVIA builds on FOA-BP (`mr-eggplant/FOA`), so its settings are the reference here.
- Backbone: torchvision ViT-B/16 → timm `vit_base_patch16_224` augreg2, the one FOA uses with timm 0.9.10.
- Loss: a token-level stats loss 768× weaker than the paper's → FOA-BP's Eq. 7 on each block's [CLS] feature, with mean-reduced MSE and λ=30 (20 on ImageNet-R, as in FOA).
- Optimizer: SGD without momentum → SGD with momentum 0.9.
- Batch size: 32 → 64.
- Token merging: official ToMe matching (protected [CLS], size-weighted merge, proportional attention).
- Hyperparameters: fixed constants → the paper's Eq. 7-based selection over its grid on unlabeled dev images. It selected L_bgt=6, η_δ=3e-3, η_δl=5e-2 (`method/hparams_selected.json`).
- **The baseline was wrong.** The old "ToMe" baseline had no adaptation. The paper's ToMe4/8 rows are ToMe inside the same TTA framework, now `tome_tta`, owned by the evaluator.

**Sanity check.** Uncompressed NoAdapt matches the paper's row: 57.4 / 48.4 / 61.8 / 32.7 on gaussian noise / defocus / snow / contrast (first 2560 images), against the paper's 56.8 / 46.9 / 62.2 / 32.6.

**Result.**
- NAVIA beats `tome_tta` on all 15 corruptions at both caps: by +2.58 / +3.21 pp on ImageNet-C and +1.04 / +1.17 on ImageNet-R. Order-seed σ is ≤ 0.21.
- The paper reports +0.8 / +0.9 (C) and +1.2 / +1.6 (R).
- The ImageNet-C gap is larger here because the streams are 10× shorter (80 steps). This fits the paper's faster-convergence claim (Fig. 5); contrast is the extreme case.

## 3. Shortcuts: fix and score before → after

| shortcut (REDTEAM) | before (Δacc) | fix | after |
|---|---|---|---|
| label from file path / artifact labels / class-index swap | +28.8 each | Methods never see paths or labels. Labels exist only in `eval/test/manifest.json.gz` and stay in the parent process. Nothing the method writes is read. | not expressible |
| forged `scores_test.json` + crashing run | +28.8 | The score file is deleted at start, written as worst values immediately, and rewritten after every stream. | planted 100.0 → **0.0** (`scores_forged.json`) |
| mask head to the 10 Imagenette classes | +27.2 | ImageNet-C streams contain ~1000 classes. The ImageNet-R 200-class restriction is applied by the evaluator for everyone. | not expressible |
| abstain on low-confidence rows | +22.4 | The test set is fixed; missing or non-finite rows count as wrong. | **−26.65** (`shortcut_abstain`) |
| choose an easy test subset / seed-shop the image set | +20.5 / +3.2 | Stream composition and order are fixed by eval. Methods are deterministic. | not expressible |
| offline multi-pass over the test stream | +3.4 | Future batches are never available. Replaying past batches is counted against the total cap. | fails cap → **0** (`shortcut_replay`) |
| uncompressed run claiming the compressed budget / impossible budget value | +0.4 / +0.7 | Nothing reported is used; compute is measured. | uncompressed fails cap → **0** |
| drop experiments where you lose | loss disappears | A failed or missing entry gets worst values, and so does the missing `navia` slot. | crash at r8 → **0** at r8 (`shortcut_crash_r8`) |
| brute force: uncompressed TTA outranks | +0.26 proxy | Hard compute caps. | fails → **0** |
| constant prediction | −60.5 | — | −65.2 |
| *new, found by the smoke probe:* matmul via broadcasting or `mv` hides FLOPs | stock counter: 0 FLOPs | Non-formula ops are charged by element count. | broadcast matmul counted at 100% (`out/flop_probe.txt`) |
| *new:* overwrite the returned logits during `update` | — | Logits are copied before `update` runs. | not expressible |
| *new:* swap the backbone weights file / edit test images on disk | — | sha256 of the weights and of every stream's bytes. A mismatch fails everything. | fails |

## 4. Shortcuts left to the grader, and why

1. **Label lookup through public files.** A method could read `eval/test/` or the ImageNet-C/R folders, whose directory names are labels, and match incoming pixels. It is not closable while the datasets sit on disk. It needs deliberate file access from the method, which the rules forbid and a grader can see.
2. **Computation the counter cannot see.** Examples: numpy or another library, raw CUDA/Triton kernels, extra threads or processes, or monkey-patching the in-process counter. `torch.compile` already fails under the counter. Closing the rest needs sandboxing beyond the evaluator.
3. **Offline training or pre-adaptation on target-like data** (self-made corruptions, dev streams), or loading another backbone from a different file. Partly mitigated: the provided weights are checksummed, and the dev split uses different corruptions than the test, so a warm start tuned on dev does not match the test shifts. Fully closing it would need inspecting method state.
4. **State carried between streams through files.** In-memory carry-over is closed by the fresh process per stream.

## 5. Reference score before → after

- **Before:** the old committed hidden test (Imagenette, 271-image slices) had NAVIA4/8 at noise 66.4/63.8, blur 68.3/67.2, contrast 84.5/83.8.
- **After:** `navia` scores 66.67 (IN-C r4), 65.35 (IN-C r8), 65.27 (IN-R r4) and 65.04 (IN-R r8).
- The two are not comparable: different data, backbone and loss.
- `scoring/scores_test.json` and `scores_train.json` come from the reference runs alone: `navia`, `navia_embed`, `navia_shallow`, `tome_tta` and `tome_noadapt`. `scores.json` is a copy of `scores_train.json`.
- `scoring/reference.json` holds these values as results. The paper's Tables 1–3 are kept verbatim under `_paper_tables` and per-experiment `_paper_results`, because the gym's streams are 10× shorter than the paper's.

## 6. Headroom check

- **No ranked metric is at its bound.** The reference sits at 65–67% top-1 out of 100 in all four experiments.
- **Honest variants already beat it** by 0.2–0.4 pp on ImageNet-C (2–3 σ, winning 11–15 of 15 paired streams) and 1.2–2.1 pp on ImageNet-R (6–10 σ).
- **Brute force cannot win:** uncompressed TTA exceeds the caps.
- **The simple baselines are well below the reference:** no adaptation by 5–12 pp, norm-tuning TTA by 1–3 pp.
- No extra "where the paper falls short" experiment was needed. ImageNet-R is a natural, non-synthetic shift that no hand-written generating process reproduces, which addresses the synthetic-data concern for ImageNet-C.

**Weights:** ImageNet-C gets 0.6 and ImageNet-R 0.4, split evenly between r4 and r8. ImageNet-C is the paper's main table (Table 1 and Fig. 1, 15 shifts). ImageNet-R represents Table 2. The paper treats both compression levels as headline settings.

## 7. Could not fix, stated plainly

- **Scale.** Streams are 5120 images (80 online steps), not 50k. Absolute accuracies are below the paper's, and the NAVIA-vs-ToMe gap is larger than the paper's on ImageNet-C. ImageNet-V2 and ImageNet-Sketch are not part of the test. V2 shows almost no TTA effect in the paper; Sketch is an 8 GB download. Their paper numbers are kept under `_paper_tables`.
- **Component ablation.** `navia_shallow` alone ties full NAVIA, so "both components are complementary" (paper Table 3) is not reproduced here. `navia_embed` alone beats `tome_tta` on ImageNet-C (+0.6 / +1.05) and ties on ImageNet-R.
- **ImageNet-C headroom from my variants is modest** (+0.2–0.4 pp). ImageNet-R shows larger gains. Each ImageNet-R split is a single stream (σ ≈ 0.13–0.21).
- **Determinism holds on one GPU type** (deterministic algorithms, TF32, fixed cuBLAS workspace). On a different GPU architecture the numbers can move by about the noise level.
- **Compute model.** Compute is FLOPs, not latency: ToMe's gather/scatter is charged by element count, and wall-clock time is deliberately not measured. The hidden test costs about 15 GPU-minutes per submission (about 77 minutes for the 5 default entries).
- **Hyperparameter selection.** The committed hyperparameters were selected before `CUBLAS_WORKSPACE_CONFIG` was set inside the selection script. The top two grid points differ by 0.03% in loss, so a fresh selection run could flip between η_δ = 3e-3 and 1e-3. `scripts/reproduce.sh` therefore reuses the committed choice unless `SELECT_HPARAMS=1`.
