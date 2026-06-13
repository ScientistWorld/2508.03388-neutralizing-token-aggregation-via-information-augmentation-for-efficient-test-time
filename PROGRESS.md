# Progress

## What Works

Implemented a NAVIA reproduction runner for torchvision ViT-B/16 with ToMe-style token merging, online entropy/statistics adaptation, LayerNorm tuning, CLS embedding augmentation, and shallow CLS bias augmentation. Baseline scripts run non-adaptive and token aggregation variants through the same artifact interface.

## Results Achieved

The resumed compute job completed the noisy ImageNet validation smoke experiment. On 256 deterministic noisy samples, non-adaptive ViT-B/16 reached 62.1% top-1 accuracy, ToMe4 reached 60.9% at token keep ratio 0.756, and NAVIA4 reached 61.3% at the same token keep ratio. NAVIA therefore runs end to end and improves over token aggregation alone, but the result is still below uncompressed noadapt.

The blur extension also completed. On 256 blurred ImageNet validation samples, non-adaptive ViT-B/16 reached 71.5%, ToMe4 reached 70.3% at token keep ratio 0.756, and NAVIA4 reached 71.1% at the same token keep ratio. NAVIA improves over ToMe4 on both evaluated corruptions, supporting the core compressed-adaptation claim.

## Deviations from Paper

The first job uses deterministic corruptions on the available shared ImageNet validation split rather than ImageNet-C/R/V2/Sketch because those OOD datasets are not present locally. The algorithmic procedure is preserved; only the evaluation data scale/domain is changed for the initial core-claim smoke run.

## What Remains

Run the high-compression `r=8` setting on noise and blur to test the paper's claim that NAVIA remains useful when token aggregation is stronger.

## Issues Encountered

`/home/user/shared/models` is mounted read-only, so the ViT-B/16 checkpoint was downloaded into workspace `data/downloads/` instead of the shared cache.

The first GPU test job was killed with Hive reporting "Job orphaned: node reassigned to a newer running job." Scripts now preserve completed artifacts and skip runs whose metadata already exists.
