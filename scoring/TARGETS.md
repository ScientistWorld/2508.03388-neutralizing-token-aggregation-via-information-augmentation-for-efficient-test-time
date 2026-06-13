# Evaluation Targets

<!-- This is high-level. IT IS ABOUT CONCEPT, NOT NUMBERS. DO NOT INCLUDE ANY ACTUAL VALUES FROM THE PAPER OR YOUR EXPERIMENTS HERE. -->

<!-- This should EXACTLY corresponds to the structure in your scores.json. -->

## Primary: imagenet_c_severity5

Tests whether an online unlabeled adaptation system improves robustness to severe common corruptions while preserving efficient inference.
- **Metric**: `avg_accuracy` (higher is better), averaged across all 15 ImageNet-C severity-5 corruptions.
- **Constraint metric**: `gflops` (lower is better), reported for the evaluated forward-pass setting.
- **How to run**: Evaluate ViT-B/16 on ImageNet-C severity level 5 in the standard online batch-processing setup and aggregate top-1 accuracy across corruptions.

## Primary: imagenet_r_v2_sketch

Tests whether the same adaptation system generalizes across natural distribution shifts, renditions, and sketch-style images.
- **Metric**: `avg_accuracy` (higher is better), averaged across ImageNet-R, ImageNet-V2, and ImageNet-Sketch.
- **Supporting metrics**: `imagenet_r_accuracy`, `imagenet_v2_accuracy`, and `imagenet_sketch_accuracy` (higher is better).
- **Constraint metric**: `gflops` (lower is better), reported for the evaluated forward-pass setting.
- **How to run**: Evaluate ViT-B/16 on each dataset with the same online unlabeled adaptation protocol, then average the three top-1 accuracies.

## Ablation: component_ablation

Tests whether the claimed improvement comes from the proposed adaptation components rather than only from the shared efficient-inference setup.
- **Metric**: `overall_avg_accuracy` (higher is better), averaged across ImageNet-C, ImageNet-R, ImageNet-V2, and ImageNet-Sketch.
- **Supporting metrics**: `imagenet_c_accuracy`, `imagenet_r_accuracy`, `imagenet_v2_accuracy`, and `imagenet_sketch_accuracy` (higher is better).
- **How to run**: Evaluate matched efficient settings while disabling neither, either one, or both claimed adaptation components, and compare the benchmark averages.
