# Problem Definition

## Research Question

How can an image classifier adapt online to unlabeled, distribution-shifted test images while reducing inference computation?

## Why It Matters

Test-time adaptation can improve robustness to corruptions and style shifts, but many adaptation methods are too expensive for real-time or edge deployment. A useful solution should preserve or improve OOD accuracy while satisfying a fixed compute budget.

## Success Criteria

A successful method should improve top-1 accuracy on shifted ImageNet-style evaluation streams relative to non-adaptive or efficiency-constrained baselines, while keeping an explicit efficiency constraint such as reduced compute, limited processed input/representation budget, or limited parameter updates.
