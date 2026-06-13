# Experiments

## imagenet_val_noise_etta

This experiment measures whether an online adaptation method improves ImageNet-style classification accuracy under a deterministic corruption while maintaining a reduced token-processing budget. It compares non-adaptive inference, token aggregation alone, and the reproduced method at matched compression rates.

## imagenet_val_blur_etta

This experiment repeats the same evaluation on Gaussian-blurred ImageNet validation images. It checks whether the compressed adaptation effect holds under a second shift rather than only on noisy images.

The blur setting also hosts the scaled component ablation comparison because it showed the clearest gain in the existing matrix. The evaluator maps blur `tome`, `navia_embed`, `navia_shallow`, and full `navia` artifacts into the paper's `component_ablation` method names as a local proxy for that ablation table.

## imagenet_val_contrast_etta

This experiment repeats the same evaluation on low-contrast ImageNet validation images. It adds a third deterministic shift so future agents can test whether gains are specific to a single corruption type or persist across different visual degradations.

The experiment is intentionally artifact-based: methods produce prediction files, and evaluation computes accuracy and efficiency metrics from those files.
