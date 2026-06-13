# Evaluation Targets

Optimize OOD top-1 accuracy under fixed efficiency budgets. The reusable local experiments are `imagenet_val_noise_etta`, `imagenet_val_blur_etta`, and `imagenet_val_contrast_etta`, each evaluating saved predictions on a deterministic corrupted ImageNet validation stream.

Target comparisons:

- Beat the non-adaptive baseline on top-1 accuracy.
- Beat efficiency-constrained baselines on top-1 accuracy without increasing `token_keep_ratio`.
- On the blur diagnostic setting, compare the full submitted configuration against reduced variants at the same efficiency budget.
- Report `samples` for each local experiment so scaled experiments are explicit; diagnostic entries report `token_keep_ratio` directly.

Paper reference targets are in `scoring/reference.json` for ImageNet-C, ImageNet-R/V2/Sketch, and component ablations.
