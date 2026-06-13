# Evaluation Targets

Optimize OOD top-1 accuracy under fixed token aggregation settings. The reusable local experiments are `imagenet_val_noise_etta`, `imagenet_val_blur_etta`, and `imagenet_val_contrast_etta`, each evaluating saved predictions on a deterministic corrupted ImageNet validation stream.

Target comparisons:

- Beat `noadapt` on top-1 accuracy.
- Beat `tome4` and `tome8` on top-1 accuracy without increasing `token_keep_ratio`.
- Report `samples` for every run so scaled experiments are explicit.

Paper reference targets are in `scoring/reference.json` for ImageNet-C, ImageNet-R/V2/Sketch, and component ablations.
