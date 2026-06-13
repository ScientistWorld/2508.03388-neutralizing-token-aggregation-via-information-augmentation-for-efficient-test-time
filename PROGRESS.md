# Progress

## What Works

Implemented a NAVIA reproduction runner for torchvision ViT-B/16 with ToMe-style token merging, online entropy/statistics adaptation, LayerNorm tuning, CLS embedding augmentation, and shallow CLS bias augmentation. Baseline scripts run non-adaptive and token aggregation variants through the same artifact interface.

## Results Achieved

The resumed compute job completed the noisy ImageNet validation smoke experiment. On 256 deterministic noisy samples, non-adaptive ViT-B/16 reached 62.1% top-1 accuracy, ToMe4 reached 60.9% at token keep ratio 0.756, and NAVIA4 reached 61.3% at the same token keep ratio. NAVIA therefore runs end to end and improves over token aggregation alone, but the result is still below uncompressed noadapt.

The blur extension also completed. On 256 blurred ImageNet validation samples, non-adaptive ViT-B/16 reached 71.5%, ToMe4 reached 70.3% at token keep ratio 0.756, and NAVIA4 reached 71.1% at the same token keep ratio. NAVIA improves over ToMe4 on both evaluated corruptions, supporting the core compressed-adaptation claim.

The high-compression r=8 extension completed. On blur, ToMe8 reached 70.3% top-1 at token keep ratio 0.513, while NAVIA8 reached 72.3% at the same token keep ratio. On noise, ToMe8 and NAVIA8 both reached 61.7% top-1, with NAVIA8 increasing mean confidence from 0.538 to 0.581. This extends the core claim to a stronger compression setting, with the strongest gain on blur.

## Deviations from Paper

The local jobs use deterministic corruptions on the available shared ImageNet validation split rather than ImageNet-C/R/V2/Sketch because those OOD datasets are not present locally. The algorithmic procedure is preserved; only the evaluation data scale/domain is changed for the scaled reproduction.

## What Remains

Run the contrast corruption setting at r=4 and r=8 to add a third shift type to the reusable local benchmark.

## Issues Encountered

`/home/user/shared/models` is mounted read-only, so the ViT-B/16 checkpoint was downloaded into workspace `data/downloads/` instead of the shared cache.

The first GPU test job was killed with Hive reporting "Job orphaned: node reassigned to a newer running job." Scripts now preserve completed artifacts and skip runs whose metadata already exists.
