# Progress

## What Works

Implemented a NAVIA reproduction runner for torchvision ViT-B/16 with ToMe-style token merging, online entropy/statistics adaptation, LayerNorm tuning, CLS embedding augmentation, and shallow CLS bias augmentation. Baseline scripts run non-adaptive and token aggregation variants through the same artifact interface.

## Results Achieved

The first compute job completed the non-adaptive baseline before the scheduler orphaned the job. On 256 deterministic noisy ImageNet validation samples, non-adaptive ViT-B/16 reached 62.1% top-1 accuracy. Token aggregation and NAVIA did not finish in that job, so no method milestone is claimed yet.

## Deviations from Paper

The first job uses deterministic corruptions on the available shared ImageNet validation split rather than ImageNet-C/R/V2/Sketch because those OOD datasets are not present locally. The algorithmic procedure is preserved; only the evaluation data scale/domain is changed for the initial core-claim smoke run.

## What Remains

Run the submitted job, inspect accuracy versus baselines, and expand to larger samples or original OOD datasets if available.

## Issues Encountered

`/home/user/shared/models` is mounted read-only, so the ViT-B/16 checkpoint was downloaded into workspace `data/downloads/` instead of the shared cache.

The first GPU test job was killed with Hive reporting "Job orphaned: node reassigned to a newer running job." Scripts now preserve completed artifacts and skip runs whose metadata already exists.
