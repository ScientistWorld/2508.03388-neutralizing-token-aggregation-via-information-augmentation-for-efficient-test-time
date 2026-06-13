# Experiment Overview

<!-- This is high-level only. Explain WHAT the experiment is trying to show, NOT HOW the method works. -->

<!-- The experiment headings here should EXACTLY match the experiment-name keys in your scores.json. -->

## imagenet_c_severity5

Tests whether the reproduced system handles strong low-level image corruptions in the paper's main corruption benchmark. The experiment measures average recognition accuracy across all corruption types while also recording inference compute, so a result only counts as strong if it improves robustness without ignoring the efficiency requirement.

## imagenet_r_v2_sketch

Tests whether the reproduced system transfers beyond synthetic corruptions to broader ImageNet distribution shifts. The experiment separately measures performance on rendition, recollected natural-image, and sketch-style datasets, then averages them to assess cross-domain robustness under the same compute-aware evaluation setting.

## component_ablation

Tests whether the paper's reported improvement is attributable to the claimed sources of benefit rather than to unrelated aspects of the evaluation setup. The experiment compares matched variants under the same benchmark conditions, with specific parts of the proposed adaptation capability removed or retained.
