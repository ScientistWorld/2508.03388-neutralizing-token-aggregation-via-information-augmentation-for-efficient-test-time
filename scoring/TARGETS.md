# Evaluation Targets

Optimize OOD top-1 accuracy under fixed token aggregation settings. The reusable local experiments are `imagenet_val_noise_etta`, `imagenet_val_blur_etta`, and `imagenet_val_contrast_etta`, each evaluating saved predictions on a deterministic corrupted ImageNet validation stream.

Target comparisons:

- Beat `noadapt` on top-1 accuracy.
- Beat `tome4` and `tome8` on top-1 accuracy without increasing `token_keep_ratio`.
- On the blur ablation setting, compare full `navia4` / `navia8` against `navia_embed4` / `navia_embed8` and `navia_shallow4` / `navia_shallow8` at the same token keep ratio.
- Report `samples` for each local ETTA experiment so scaled experiments are explicit; ablation entries report `token_keep_ratio` directly.

Paper reference targets are in `scoring/reference.json` for ImageNet-C, ImageNet-R/V2/Sketch, and component ablations.
