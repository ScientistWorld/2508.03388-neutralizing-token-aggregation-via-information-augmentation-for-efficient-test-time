# Research Direction

## Research Problem

This benchmark studies efficient online test-time adaptation for pretrained ViT image classifiers under ImageNet distribution shifts. The central question is how to preserve or improve OOD recognition accuracy while reducing inference compute relative to conventional TTA pipelines.

## Core Contribution

The contribution area is compute-aware TTA for ViTs: adapting a fixed pretrained model on unlabeled test batches while maintaining a measured efficiency advantage. Future scientists should improve the adaptation mechanism, the efficient inference mechanism, or their interaction, but the work must still address the same accuracy-efficiency trade-off.

## Approach Scope

Scientists may modify the test-time update objective, the lightweight parameters or states updated during adaptation, token reduction or routing policies, confidence filtering, statistics alignment, scheduling, or hyperparameter selection. Changes should remain online, unlabeled, and compatible with a fixed ViT-B/16 classifier. The method may use different efficient token processing than the paper as long as it is evaluated under the same compute-aware protocol.

## Out of Bounds

- Replacing the task with offline domain adaptation, supervised target fine-tuning, or source retraining.
- Beating the target by using a larger backbone, an ensemble, or a richer pretrained model.
- Ignoring the efficiency side of the claim by adding repeated inference passes, expensive search, or high-compute augmentation loops without scoring that extra compute.
- Optimizing for a different problem such as calibration only, open-set detection, or adversarial robustness without reporting the required OOD classification targets.
