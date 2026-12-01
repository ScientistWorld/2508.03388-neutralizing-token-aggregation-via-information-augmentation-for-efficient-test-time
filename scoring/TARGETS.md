# Evaluation Targets

Ranked experiments (all in `scoring/scores_test.json` / `scores_train.json`, one entry per submission and baseline):

| experiment | ranked metric | weight | what a better method does |
|---|---|---|---|
| `imagenet_c_r4` | `avg_accuracy` (mean top-1 over the corruption streams) | 0.3 | higher accuracy under severe corruptions at the moderate compute cap |
| `imagenet_c_r8` | `avg_accuracy` | 0.3 | the same at the tight compute cap |
| `imagenet_r_r4` | `accuracy` (top-1 over ImageNet-R's 200 classes) | 0.2 | higher accuracy under rendition shift at the moderate cap |
| `imagenet_r_r8` | `accuracy` | 0.2 | the same at the tight cap |

Constraint (every experiment): measured `forward_gflops_per_image` and `total_gflops_per_image` must stay under the operating point's caps (`briefing/evaluation.md`); otherwise the entry is failed and gets worst values. Compute below the cap is reported, not rewarded.

Comparisons the scores support (same streams, same order, same caps for every method):

- **vs. the compressed model without adaptation** (`tome_noadapt`): adaptation must recover accuracy lost to the shift.
- **vs. the standard adaptation scheme at the same cap** (`tome_tta`): the paper's central claim is that its method beats this at both caps on both shift types.
- **component ablation** (paper Table 3): `navia_embed` and `navia_shallow` are the reference method with only one of its two added components; the paper reports each component helps and both together are best.
- **vs. the reference** (`navia`): the slot every attempt is ranked against.

Paper-reported numbers (ImageNet-C/R/V2/Sketch over full 50k-image streams, component ablations) are kept in `scoring/reference.json` under keys starting with `_`; this gym uses 5120-image streams, so absolute accuracies are lower than the paper's and are not targets.
