# Experiments

## imagenet_val_noise_etta

This experiment measures whether an online adaptation method improves ImageNet-style classification accuracy under a deterministic corruption while maintaining a reduced token-processing budget. It compares non-adaptive inference, token aggregation alone, and the reproduced method at matched compression rates.

## imagenet_val_blur_etta

This experiment repeats the same evaluation on Gaussian-blurred ImageNet validation images. It checks whether the compressed adaptation effect holds under a second shift rather than only on noisy images.

The experiment is intentionally artifact-based: methods produce prediction files, and evaluation computes accuracy and efficiency metrics from those files.
