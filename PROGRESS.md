# Progress

## What Works

Implemented a NAVIA reproduction runner for torchvision ViT-B/16 with ToMe-style token merging, online entropy/statistics adaptation, LayerNorm tuning, CLS embedding augmentation, and shallow CLS bias augmentation. Baseline scripts run non-adaptive and token aggregation variants through the same artifact interface.

## Results Achieved

No compute-node results yet in this turn. `scripts/run.sh` is configured to run a smoke-size ImageNet validation corruption experiment and write `scoring/scores.json`.

## Deviations from Paper

The first job uses deterministic corruptions on the available shared ImageNet validation split rather than ImageNet-C/R/V2/Sketch because those OOD datasets are not present locally. The algorithmic procedure is preserved; only the evaluation data scale/domain is changed for the initial core-claim smoke run.

## What Remains

Run the submitted job, inspect accuracy versus baselines, and expand to larger samples or original OOD datasets if available.

## Issues Encountered

`/home/user/shared/models` is mounted read-only, so the ViT-B/16 checkpoint was downloaded into workspace `data/downloads/` instead of the shared cache.
