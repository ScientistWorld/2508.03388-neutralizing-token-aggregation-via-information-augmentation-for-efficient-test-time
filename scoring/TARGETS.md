# Evaluation Targets

Optimize OOD top-1 accuracy under a fixed token aggregation setting. The primary reusable experiment in this workspace is `imagenet_val_noise_etta`, which evaluates saved predictions on a deterministic corrupted ImageNet validation stream.

Target comparisons:

- Beat `noadapt` on top-1 accuracy.
- Beat `tome4` and `tome8` on top-1 accuracy without increasing `token_keep_ratio`.
- Report `samples` for every run so scaled experiments are explicit.

Paper reference targets are in `scoring/reference.json` for ImageNet-C, ImageNet-R/V2/Sketch, and component ablations.
