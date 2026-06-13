# NAVIA Reproduction Plan

Minimum core claim:

1. Use ImageNet-style OOD data and ViT-B/16.
2. Run a non-adaptive baseline and a ToMe token-aggregation baseline.
3. Run NAVIA with the same token aggregation rate.
4. Score top-1 accuracy and token keep ratio from saved prediction artifacts.

The first submitted job uses deterministic corruption on the shared ImageNet validation split because the original OOD benchmarks are not present locally. The method computation remains NAVIA: online entropy/statistics TTA, ToMe-style token merging, LayerNorm tuning, CLS embedding augmentation, and shallow CLS bias augmentation.
