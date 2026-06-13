# Progress

## What Works

Implemented a NAVIA reproduction runner for torchvision ViT-B/16 with ToMe-style token merging, online entropy/statistics adaptation, LayerNorm tuning, CLS embedding augmentation, and shallow CLS bias augmentation. Baseline scripts run non-adaptive and token aggregation variants through the same artifact interface.

## Results Achieved

The resumed compute job completed the noisy ImageNet validation smoke experiment. On 256 deterministic noisy samples, non-adaptive ViT-B/16 reached 62.1% top-1 accuracy, ToMe4 reached 60.9% at token keep ratio 0.756, and NAVIA4 reached 61.3% at the same token keep ratio. NAVIA therefore runs end to end and improves over token aggregation alone, but the result is still below uncompressed noadapt.

## Deviations from Paper

The first job uses deterministic corruptions on the available shared ImageNet validation split rather than ImageNet-C/R/V2/Sketch because those OOD datasets are not present locally. The algorithmic procedure is preserved; only the evaluation data scale/domain is changed for the initial core-claim smoke run.

## What Remains

Run the added blur setting to check whether the NAVIA-over-ToMe effect holds beyond the initial noisy stream, then decide whether to claim `core_claim` or continue tuning.

## Issues Encountered

`/home/user/shared/models` is mounted read-only, so the ViT-B/16 checkpoint was downloaded into workspace `data/downloads/` instead of the shared cache.

The first GPU test job was killed with Hive reporting "Job orphaned: node reassigned to a newer running job." Scripts now preserve completed artifacts and skip runs whose metadata already exists.
