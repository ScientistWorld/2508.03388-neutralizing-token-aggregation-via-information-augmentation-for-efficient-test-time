# Experiments

## imagenet_val_noise_etta

This experiment measures whether an online adaptation method improves ImageNet-style classification accuracy under a deterministic corruption while maintaining a reduced compute budget. It compares saved prediction artifacts from non-adaptive, efficiency-constrained, and adaptive submissions at matched budgets.

## imagenet_val_blur_etta

This experiment repeats the same evaluation on Gaussian-blurred ImageNet validation images. It checks whether the adaptation effect holds under a second shift rather than only on noisy images.

## imagenet_val_contrast_etta

This experiment repeats the same evaluation on low-contrast ImageNet validation images. It adds a third deterministic shift so future agents can test whether gains are specific to a single corruption type or persist across different visual degradations.

## component_ablation

This diagnostic experiment compares multiple submitted variants at the same efficiency budgets on the blur stream. Its purpose is to check whether the full submitted configuration improves over reduced variants under the same data and compute constraints.

All experiments are intentionally artifact-based: methods produce prediction files, and evaluation computes accuracy and efficiency metrics from those files.
