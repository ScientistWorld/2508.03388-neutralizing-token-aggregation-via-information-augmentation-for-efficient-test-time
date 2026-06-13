# Evaluation

## Metrics

- `top1_accuracy`: percentage of examples whose predicted class equals the ImageNet label. Higher is better.
- `token_keep_ratio`: average final token budget proxy relative to the uncompressed ViT-B/16 sequence. Lower is more efficient.
- `gflops`: paper-reported floating-point operation count where available. Lower is more efficient.
- `samples`: number of evaluated images, reported to make scaled reproductions transparent.

## Baselines and Targets

The paper reports ViT-B/16 on ImageNet-C severity 5, ImageNet-R, ImageNet-V2, and ImageNet-Sketch. The central target is to outperform token aggregation alone at the same compression rate while preserving the efficiency gain.

## Evaluation Protocol

Methods write prediction JSONL artifacts containing `label`, `prediction`, and `confidence`. `scripts/evaluate.sh` reads those artifacts only and writes `scoring/scores.json`; it does not import or rerun `method/`. The initial reproduction uses a deterministic corrupted ImageNet validation stream so the pipeline can run with available data while preserving the online unlabeled evaluation procedure.
