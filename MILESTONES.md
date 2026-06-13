# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 03:08] - core_claim_plus
- Implemented NAVIA's actual ETTA computation: ToMe-style token aggregation, online entropy/statistics adaptation, LayerNorm tuning, CLS embedding augmentation, and shallow CLS bias augmentation.
- Ran artifact-based evaluations on deterministic ImageNet validation shifts for noise, blur, and contrast at r=4 and r=8 compression.
- NAVIA improves over matched ToMe compression on blur and noise, with the strongest gain on blur at r=8, while preserving the reduced token keep ratio.

### [2026-06-13 03:13] - core_claim
- Continued-agent audit found the implementation and evaluator are real, but `scripts/download.sh` could not populate the dataset path on a fresh clone because full ImageNet is gated.
- Replaced the dataset failure path with a verified public Imagenette2-160 download that preserves ImageNet class IDs and the same online ETTA procedure.
- Reset current milestone to `core_claim` pending a fresh compute run on the portable dataset path.

### [2026-06-13 03:18] - core_claim
- Job `aafe8049-6bd` ran successfully but evaluated only 10 samples on Imagenette because the sampler allocated samples assuming 1000 classes.
- Fixed `ImageNetStream` to allocate samples using the actual number of available class folders.
- Submitting a rerun to regenerate meaningful portable-dataset scores.

## Stop Justification
- Continuing from reset milestone; fresh portable-dataset job pending.
