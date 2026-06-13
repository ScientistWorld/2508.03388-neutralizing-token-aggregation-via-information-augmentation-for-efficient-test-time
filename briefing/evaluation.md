# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure - do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

- **Top-1 accuracy (%):** Percentage of examples whose predicted class matches the ground-truth label. Higher is better.
- **Average accuracy (%):** Mean top-1 accuracy across all evaluated shifts in an experiment. For ImageNet-C this averages the 15 severity-5 corruptions; for ImageNet-R/V2/Sketch this averages the three datasets.
- **GFLOPs:** Approximate forward-pass compute for the evaluated ViT-B/16 setting. Lower is better and is a constraint metric, not a substitute for accuracy.

## Baselines and Targets

The reference model family is ViT-B/16 evaluated in an online unlabeled test-time adaptation setting. Important published reference points are:

- ImageNet-C severity 5: NoAdapt reports 55.5% average accuracy at 15.71 GFLOPs; the strongest uncompressed TTA baseline in Table 1 is DeYO at 68.2% and 31.42 GFLOPs.
- ImageNet-C severity 5 under efficient settings: ToMe4 reports 69.9% at 14.29 GFLOPs; ToMe8 reports 68.9% at 12.22 GFLOPs; NAVIA4 reports 70.7% at 14.29 GFLOPs; NAVIA8 reports 69.8% at 12.22 GFLOPs.
- ImageNet-R/V2/Sketch: ToMe4 reports 65.0% average accuracy, ToMe8 reports 64.5%, NAVIA4 reports 66.0%, and NAVIA8 reports 65.6%. The matching `r=4` and `r=8` compute settings use 14.29 and 12.22 GFLOPs, respectively.

## Evaluation Protocol

Evaluate on the paper's four OOD benchmarks with ViT-B/16: ImageNet-C severity level 5, ImageNet-R, ImageNet-V2, and ImageNet-Sketch. Use online batch processing on unlabeled test data, report predictions before any update caused by that same batch, and keep preprocessing consistent across adaptation and evaluation. Use batch size 64 when reproducing the paper's main setting. Report per-dataset or per-corruption accuracy and the appropriate average; also report GFLOPs for the evaluated compression or inference setting.
