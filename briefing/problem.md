# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here - only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

How can a pretrained ViT image classifier be adapted online to unlabeled out-of-distribution test batches while also reducing inference compute? The challenge is to improve robustness under distribution shifts without relying on target-domain labels, offline retraining, larger backbones, or substantially more inference work than a standard forward pass.

## Why It Matters

Practical deployments often face changing visual domains and limited compute budgets. A useful solution should handle severe corruptions and style shifts while remaining viable for latency-sensitive or resource-constrained inference.

## Success Criteria

A successful system should improve top-1 accuracy on standard OOD ImageNet benchmarks and maintain a favorable compute profile. Evaluation must report both benefit metrics, such as average accuracy, and constraint metrics, such as GFLOPs or latency-equivalent compute cost.
