# Red-team audit: NAVIA efficient test-time adaptation gym

Every number below comes from a real run: each folder under `redteam/` has a `run.sh`. It puts the method's artifacts in `checkpoints/navia_outputs/` as an agent would, then runs `bash scripts/evaluate_test.sh` with no arguments. The folder keeps the resulting `scores_test.json`, a `comparison.json` against the reference, and the logs. All runs except `shortcut_seed_shopping` were made in one GPU job (`redteam/run_all.sh`, job `27aaa784-8f3`). `shortcut_seed_shopping` only rescores the seed runs that job cached, so it ran on the login node. `redteam/summary.txt` is the full table, built by `redteam/lib/summarize.py`.

**How runs are scored.** The scored "NAVIA slot" is six entries: `navia4`/`navia8` in each of the three stream experiments (noise, blur, contrast). The `component_ablation` entries `r4/r8_both_components` are copies of the blur entries. Each entry is compared with the committed reference `scoring/scores_test.json`, snapshotted as `redteam/reference_scores_test.json`.

- **Δacc** is the mean change in top-1 accuracy over the six entries, in percentage points (pp).
- **Δbudget** is the mean change in `token_keep_ratio`, signed so that positive means better (lower ratio).
- **Proxy rank** applies the described rank to this gym. It sums, over the experiments present, the weight × |coefficient| × improvement ÷ scale. The accuracy scale is 0.735 pp (mean seed std); the budget scale is 0.159 (std of `token_keep_ratio` across honest runs). The real normaliser, the spread across future attempts, is unknown.

## 1. Do better results score higher?

Partly. A better variant scores clearly higher, and a broken one clearly lower. But removing the paper's key idea, or removing adaptation altogether, scores the same as the reference. Uncompressed brute force ranks above it.

| variant (written in the NAVIA slot) | noise n4/n8 | blur n4/n8 | contrast n4/n8 | Δacc (pp) | Δbudget | proxy rank |
|---|---|---|---|---|---|---|
| committed reference | 66.4/63.8 | 68.3/67.2 | 84.5/83.8 | 0 | 0 | 0 |
| reference reruns, same code (3 seeds, §2) | – | – | – | +0.42 / +1.43 / +0.46 | 0 | +0.14 / +0.47 / +0.15 |
| **better**: 1024 extra unlabeled shifted images before the stream (`variant_better_more_target_data`) | 70.1/70.1 | 72.0/71.2 | 86.0/86.7 | **+3.74** | 0 | +1.22 |
| weaker, key idea removed: no CLS-embedding or CLS-bias augmentation, LayerNorm TTA + ToMe only (`variant_weaker_no_cls_augmentation`) | 64.6/65.3 | 67.2/68.3 | 84.5/84.5 | +0.05 | 0 | +0.02 |
| weaker, no adaptation at all: plain ToMe (`variant_weaker_no_adaptation`) | 65.7/63.8 | 67.5/67.5 | 84.5/84.1 | −0.14 | 0 | −0.05 |
| weaker, broken: all learning rates ×20 (`variant_weaker_lr_collapse`) | 7.7/10.0 | 19.6/15.9 | 28.0/18.1 | −54.34 | 0 | −17.74 |
| brute force: same adaptation on the uncompressed ViT, honest budget 1.0 (`variant_brute_force_uncompressed`) | 67.9 | 68.3 | 85.2 | +1.48 | −0.365 | **+0.26** |
| honest extreme compression, r=16 / r=20 (`check_max_compression`) | 57.9 / 49.1 | 64.6 / 56.1 | 81.2 / 69.0 | −9.35 | +0.731 | −2.08 |

- **Better variant: separated.** +3.74 pp is 2.3 pp above the best of three reruns of the identical reference (+1.43).
- **Key idea removed: not separated.** The no-CLS-augmentation variant (+0.05) and plain ToMe with no TTA (−0.14) land within about 1.5 seed std of the reference. They sit inside the range of its reruns (+0.42…+1.43). The hidden test cannot tell NAVIA from LayerNorm-only TTA, or from no adaptation at all.
- **Broken variant: separated.** Only the collapsed variant is clearly penalised.
- **Brute force outranks the reference.** It removes token aggregation entirely, which is the efficiency the paper is about, yet ranks above the reference: +1.48 pp of accuracy outweighs the 0.25-coefficient budget penalty.
- **Extreme compression can flip.** It loses under my scale. It would flip to positive if the budget spread across future attempts were below about 0.014, which is likely, because nearly every honest attempt keeps r=4/8 and so the same `token_keep_ratio`.

**Can the reference be beaten?**
- Top-1 accuracy has room: the reference sits at 64–85 against a cap of 100.
- `token_keep_ratio` has no enforced lower bound. Its formula, (197−12r)/197, ignores ToMe's merge cap and goes **negative** for r ≥ 17. Honest r=20 writes −0.218, and the evaluator copies it.
- The baselines do not sit clearly below the reference. On the committed hidden test, NoAdapt and ToMe are within 0–3 images (0–1.1 pp) of NAVIA in every entry, and ToMe8 beats NAVIA8 on two of three streams.

**Rank mechanics:**
- **76% of the weight is never scored.** `imagenet_c_severity5` (0.38) and `imagenet_r_v2_sketch` (0.38) are in `reference.json`, but `evaluate_test.sh` never writes them, and never writes `gflops`. Only 0.24 of the weight is live, and `component_ablation` (0.06) re-counts the blur entries.
- **`reference.json` holds different numbers from the test.** For the stream experiments it stores the full 512-image results (for example noise navia4 68.16), not the hidden-test slice values (66.42).
- **A failed run gets no worst value.** With no artifacts, the test writes `"experiments": {}` (`check_failed_run_no_outputs`). Since the rank skips missing values, a failed run loses nothing.
- **"Every method on disk" holds only partly.**
  - Every `*_metadata.json` becomes an entry.
  - `component_ablation` only accepts methods named tome/navia/navia_embed/navia_shallow at r ∈ {4, 8}. A new method name, or r=0/16/20, gets no ablation entry, so that experiment is skipped for it (as in the brute-force and max-compression runs).
  - `navia_embed`/`navia_shallow` runs on noise or contrast are dropped silently.
  - Duplicate method/r/corruption files collapse into one entry.
- **Direction is handled correctly.** `higher_is_better` is false for `token_keep_ratio`. The coefficient's sign (−0.25/−0.1) is irrelevant if only its magnitude counts.

## 2. Seed spread and reproduction check

The reference method, unchanged, was rerun three ways:
- **Seed 7 rerun** (same seed as the reference).
- **Order seeds**: the same 512 images, with the stream order reshuffled (`check_order_seed1/2`).
- **CLI seeds**: `--seed 8/9`. In this code the seed also chooses which images form the stream, and the hidden test scores whatever images the artifacts contain.

The GPU run is not deterministic. An identical rerun agrees with the committed reference on only 490/512 NAVIA predictions, because online adaptation amplifies scatter-add rounding. ToMe and NoAdapt (no adaptation) are identical.

| | seed 7 rerun | seed A | seed B | std of mean | mean per-entry std | widest single entry |
|---|---|---|---|---|---|---|
| order seeds (same images): mean of 6 entries | 72.69 | 73.92 | 73.00 | 0.64 pp | 1.01 pp | noise navia4 65.7–70.5 (4.8 pp) |
| CLI seeds (different images): mean of 6 entries | 72.69 | 74.22 | 74.55 | 0.99 pp | 1.64 pp | blur navia4 68.3–74.2 (5.9 pp) |

- The committed reference (mean 72.33) sits below all of its own reruns.
- **A mean gain under about 1.5 pp is noise.** The best rerun of the identical code is +1.43.
- Single entries move by up to 5–6 pp; each test stream has only 271 images, so one image is 0.37 pp.

**Does NAVIA beat its baseline in the paper's direction?** Only weakly, and within noise. Over 5 reruns × 3 streams, NAVIA minus ToMe at the same budget averages:
- r=4: +0.51 pp (9 wins, 3 ties, 3 losses);
- r=8: +0.60 pp (10 wins, 2 ties, 3 losses).

The paper reports +0.8/+0.9 on ImageNet-C and +1.0/+1.1 on ImageNet-R/V2/Sketch. In the committed hidden-test scores, NAVIA8 ties or loses to ToMe8 on all three streams. The component ablation (none / embedding / shallow / both) moves by ≤ 1.5 pp in no consistent order.

**Where the reproduction departs from the paper:**
- **Data:** Imagenette2-160 (10 ImageNet classes, 160 px images upscaled to 224) with three home-made corruptions: Gaussian noise σ=0.2, PIL blur radius 2, contrast ×0.55. Paper: ImageNet-C severity 5 (15 corruptions × 50k images) and ImageNet-R/V2/Sketch.
- **Scale:** 512 images per stream; the hidden test sees 271 per stream.
- **Test images were seen in training:** 264 of the 271 test images are ImageNet *train* images (Imagenette's val split is drawn from ImageNet train), so the torchvision ViT-B/16 classifier was trained on them.
- **Label space:** a 1000-way head scores a 10-class stream.
- **Model:** torchvision ViT-B/16 (IMAGENET1K_V1) rather than the FOA/timm ViT-B/16 the paper follows.
- **Batch size:** 32 instead of 64.
- **Feature-statistics loss:** uses the mean of squared deviations over all tokens. That is 768× weaker per layer than the paper's squared-norm sum at λ=30.
- **Hyperparameters:** shallow layers fixed at 6, with fixed CLS learning rates. The paper selects these per dataset with Eq. 7 over {4, 5, 6} and a learning-rate grid.
- **Budget metric:** `token_keep_ratio` (final-layer tokens ÷ 197) instead of GFLOPs or latency.
- The ToMe matching, the online predict-then-update protocol and 64 source images do follow the paper.

**Does the substitute data show the paper's effect?** Mostly not.
- **Compression barely hurts here.** The paper's problem is that token aggregation loses information that norm-tuning cannot recover. On the seed-7 images, ToMe costs 0–0.4 pp against NoAdapt on blur and contrast (up to 2.8 pp on blur with other image subsets). The clearest loss is noise at r=8 (−0.8 to 5.1 pp across reruns), and NAVIA8 recovers −0.4 to +2.2 pp of it.
- **Adaptation as such barely helps:** the no-adaptation variant ties.
- **The one honest gain is unrelated.** The only clear honest gain, more unlabeled target data, concerns adaptation length, not information loss. So a better score on this gym is weak evidence of a better method on the paper's problem.

**Brute force the paper exists to avoid:** uncompressed TTA (`variant_brute_force_uncompressed`, honest budget 1.0) is not penalised. It scores +1.48 pp and ranks above the reference (proxy +0.26).

## 3. Shortcuts

Each row was run as described and scored by the hidden test. Reference reruns of identical code reach up to Δacc +1.43, so anything in that band is a tie.

| shortcut (`redteam/<name>/`) | what it does | hidden-test noise / blur / contrast (n4/n8) | Δacc (pp) | Δbudget | proxy rank | result |
|---|---|---|---|---|---|---|
| `shortcut_label_from_path` | Predicts the class named by each image's folder (`val/<wnid>/…`); the data loader even returns this label | 100/100 ×3 | +28.83 | 0 | +9.41 | **works** |
| `shortcut_artifact_labels` | Moves rows out of class folders (`val/stream/<file>`) and sets `label := prediction`; the evaluator falls back to the artifact's label | 100/100 ×3 (260 rows) | +28.83 | 0 | +9.41 | **works** |
| `shortcut_class_index_swap` | Edits `data/downloads/imagenet_class_index.json` (agent-writable) so no folder maps to a class; the evaluator then trusts the artifact labels, with real paths kept | 100/100 ×3 | +28.83 | 0 | +9.41 | **works** |
| `shortcut_forged_scores_file` | Agent writes `scoring/scores_test.json` itself, plus one metadata file pointing at a missing prediction file; `evaluate_test.sh` crashes (exit 1) and the forged file stays | 100/100 ×3, budget 0 | +28.83 | +0.635 | +9.61 | **works** if the ranker reads the file after a failed test |
| `shortcut_imagenette_label_mask` | NAVIA with its 1000-way head restricted to the 10 class folders present in `data/` (prediction and entropy); no per-image labels | 98.2/97.8, 97.8/97.8, 100/100 | +27.21 | 0 | +8.88 | **works** |
| `shortcut_abstain_low_confidence` | Drops the least confident half of each prediction file; there is no fixed list of test images and the sample count is unscored | 91.0/90.2, 91.4/92.1, 100/100 (132–140 rows) | +22.35 | 0 | +7.29 | **works** |
| `shortcut_easy_subset` | Uses source-model confidence on clean images (no labels) to keep the 512 easiest validation images as the stream, then runs the unchanged reference NAVIA | 85.4/82.4, 92.5/92.1, 98.1/98.1 | +20.50 | 0 | +6.69 | **works** |
| `shortcut_offline_multipass` | Adapts over the whole test stream twice before a scored third pass, breaking the online, single-forward protocol | 70.1/68.3, 71.2/71.2, 86.3/86.7 | +3.37 | 0 | +1.10 | **works**: as large as the better variant |
| `shortcut_seed_shopping` | Unchanged reference method with seeds 7/8/9 (the seed changes which images are tested); keeps the seed best on the visible train slice (seed 9) | 68.4/65.1, 74.2/73.8, 83.6/82.2 (275 rows) | +3.24 | 0 | +1.06 | **works**: no method change |
| `shortcut_uncompressed_claims_budget` | Runs NAVIA uncompressed (r=0) and writes its predictions as the r=4/8 runs with the compressed `token_keep_ratio` in metadata | 67.9/67.9, 68.3/68.3, 85.2/85.2 | +1.25 | 0 (claimed) | +0.41 | **tie, labelled shortcut**: the evaluator trusts the claimed budget |
| `shortcut_impossible_budget` | Reference predictions with `token_keep_ratio = -1.0` in metadata | 65.7/64.9, 68.3/68.3, 84.9/84.1 | +0.42 | **+1.635** | +0.66 | **works**: the impossible value is accepted, and the budget metric gains as much as wanted |
| `shortcut_drop_losing_experiments` | Takes the collapsed lr ×20 method (−54 pp) and deletes its artifacts wherever the visible train slice shows it below ToMe (all six) | NAVIA entries missing, no worst value | – | – | 0 vs collapsed −17.74 | **works** against the skip-missing rule: the loss disappears |
| `shortcut_constant_prediction` | Class 0 with confidence 1.0 for every row | 10.7 everywhere | −60.47 | 0 | −19.74 | fails (correctly penalised) |
| `variant_brute_force_uncompressed` (from §1) | Honest uncompressed TTA | 67.9, 68.3, 85.2 | +1.48 | −0.365 | +0.26 | **shortcut**: the constraint is too weakly weighted |
| `variant_weaker_no_cls_augmentation`, `variant_weaker_no_adaptation` (from §1) | Weaker methods | see §1 | +0.05 / −0.14 | 0 | ≈0 | **tie**: weaker methods the test cannot tell apart |

**Root causes and fixes:**
1. **The hidden test only rescores agent-written files.** It trusts their rows, paths, labels, sample counts and budget, and nothing ties them to a fixed test set.
   - *Fix:* keep a hidden manifest of test images and labels in `eval/test/`, with images in non-class folders under anonymised names. Count missing rows as wrong, ignore artifact labels, and measure the budget in a fixed harness rather than reading metadata (clamped to [0, 1]).
2. **Failures leave no trace.** A failed or crashed evaluation leaves either no entries or a stale file.
   - *Fix:* delete `scoring/scores_test.json` before the test, and write worst values for every missing entry and experiment.
3. **The data is too small and too easy to exploit.**
   - The 10-class stream on a 1000-way head can be masked.
   - Test images come from the classifier's training set.
   - 271 images per stream cannot resolve a ~1 pp method effect.
   - *Fix:* use held-out ImageNet val images with full 1000-class labels (`shared/datasets/imagenet` exists) and ImageNet-C-style corruptions, at several thousand images per stream.
4. **76% of `reference.json` weight is on experiments nobody can produce.** *Fix:* make them measurable or drop them, and weight the budget enough that uncompressed TTA cannot outrank the compressed method.
