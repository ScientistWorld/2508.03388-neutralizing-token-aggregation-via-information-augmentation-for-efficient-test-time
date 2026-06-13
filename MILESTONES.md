# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-13 03:08] - core_claim_plus
- Implemented NAVIA's actual ETTA computation: ToMe-style token aggregation, online entropy/statistics adaptation, LayerNorm tuning, CLS embedding augmentation, and shallow CLS bias augmentation.
- Ran artifact-based evaluations on deterministic ImageNet validation shifts for noise, blur, and contrast at r=4 and r=8 compression.
- NAVIA improves over matched ToMe compression on blur and noise, with the strongest gain on blur at r=8, while preserving the reduced token keep ratio.

## Stop Justification
- Completed at milestone `core_claim_plus`.
