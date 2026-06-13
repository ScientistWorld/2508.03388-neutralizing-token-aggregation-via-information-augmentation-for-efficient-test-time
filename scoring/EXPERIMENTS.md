# Experiments

## imagenet_val_noise_etta

This experiment measures whether an online adaptation method improves ImageNet-style classification accuracy under a deterministic corruption while maintaining a reduced token-processing budget. It compares non-adaptive inference, token aggregation alone, and the reproduced method at the same compression rate.

The experiment is intentionally artifact-based: methods produce prediction files, and evaluation computes accuracy and efficiency metrics from those files.
