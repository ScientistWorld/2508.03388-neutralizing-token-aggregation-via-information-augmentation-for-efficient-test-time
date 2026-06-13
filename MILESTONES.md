# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-13 02:20] - none
- Read the paper and identified NAVIA as ToMe token aggregation plus online TTA with LayerNorm tuning, CLS embedding augmentation, and shallow CLS bias augmentation.
- Implemented code and scripts for a first compute-node smoke run; results are not available yet, so no execution milestone is claimed.

### [2026-06-13 02:45] - none
- First GPU test job completed the non-adaptive baseline but was orphaned by the scheduler before ToMe or NAVIA ran.
- Recorded the partial baseline score and patched scripts to resume from completed metadata.

### [2026-06-13 02:55] - method_runs
- NAVIA completed end to end on 256 noisy ImageNet validation samples.
- NAVIA4 improved over ToMe4 at the same token budget, but additional settings are needed before a stronger claim.

### [2026-06-13 03:00] - core_claim
- NAVIA4 improved over ToMe4 at the same token keep ratio on both noisy and blurred ImageNet validation streams.
- Efficiency constraint is measured by `token_keep_ratio`; NAVIA and ToMe are compared at the same value.

### [2026-06-13 03:05] - core_claim_plus
- Added the stronger r=8 token aggregation setting on both noise and blur.
- NAVIA8 substantially improved over ToMe8 on blur at the same token keep ratio; on noise it matched ToMe8 top-1 while increasing mean confidence.

### [2026-06-13 03:10] - core_claim_plus
- Added a third contrast shift at r=4 and r=8.
- Contrast is a neutral/negative top-1 case for NAVIA, but it is now measured in the same artifact-based evaluator and keeps the gym honest for future improvements.
