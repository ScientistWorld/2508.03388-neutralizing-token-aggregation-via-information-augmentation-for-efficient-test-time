# Neutralizing Token Aggregation via Information Augmentation for Efficient Test-Time Adaptation

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2508.03388"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2508.03388-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2508.03388](https://arxiv.org/abs/2508.03388) |
|:---|:---|
| **Domain** | Computer Vision / Robustness / Test-Time Adaptation |
| **TL;DR** | NAVIA combines ViT token aggregation with lightweight CLS-token information augmentation to improve OOD accuracy while reducing inference computation. |

## Summary

The paper studies efficient test-time adaptation for Vision Transformers under distribution shift. Directly combining token aggregation with existing TTA methods reduces compute but loses accuracy. NAVIA adds trainable information to the pretrained CLS token at the input and shallow layers, optimized online with entropy and feature-statistics losses. Reported results show better accuracy than compressed TTA baselines at similar FLOPs.

## Problem

How can an image classifier adapt online to unlabeled, distribution-shifted test images while reducing inference computation?

## The paper's method

NAVIA addresses efficient test-time adaptation by compensating for information loss caused by token aggregation in ViTs.

## Key results of the paper

- On ImageNet-C severity 5, NAVIA4 reports 70.7% average accuracy at 14.29 GFLOPs versus ToMe4 at 69.9%.
- On ImageNet-R/V2/Sketch, NAVIA4 reports 66.0% average accuracy versus ToMe4 at 65.0%.
- Component ablations show both CLS embedding and shallow CLS bias augmentation contribute to the final result.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +21.0 |
| `gpt-5.5-xhigh` | +6.2 |
| `gpt-5.6-luna-xhigh` | -154.4 |
| `gpt-5.6-terra-xhigh` | -218.4 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2508.03388 --mode innovate --agent claude-code
sw evaluate 2508.03388
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

