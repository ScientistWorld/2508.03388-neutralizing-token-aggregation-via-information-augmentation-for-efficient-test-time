# Paper's Method

## Key Contribution

NAVIA addresses efficient test-time adaptation by compensating for information loss caused by token aggregation in ViTs.

## Approach

The method applies ToMe-style token aggregation during ViT inference to reduce the number of processed image tokens. During online test-time adaptation, it updates LayerNorm parameters, a learned additive augmentation on the pretrained CLS embedding, and learned additive CLS biases in shallow transformer layers. These parameters are optimized after each batch using entropy minimization plus a feature-statistics discrepancy loss against source-domain feature statistics.

## Main Claims

- Primary: NAVIA improves the accuracy-efficiency trade-off for test-time adaptation under distribution shift.
- Secondary: CLS embedding augmentation and shallow CLS bias augmentation each improve performance, and shallow layer bias placement is better than deep or uniform placement.
- Constraint: the method should retain token-aggregation efficiency rather than recovering accuracy by removing compression or adding expensive repeated forward passes.
