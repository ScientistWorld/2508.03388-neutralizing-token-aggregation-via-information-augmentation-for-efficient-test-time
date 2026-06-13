# Overview

- **Paper ID:** 2508.03388
- **Title:** Neutralizing Token Aggregation via Information Augmentation for Efficient Test-Time Adaptation
- **Domain:** Computer Vision / Robustness / Test-Time Adaptation
- **TL;DR:** NAVIA combines ViT token aggregation with lightweight CLS-token information augmentation to improve OOD accuracy while reducing inference computation.

## Short Summary

The paper studies efficient test-time adaptation for Vision Transformers under distribution shift. Directly combining token aggregation with existing TTA methods reduces compute but loses accuracy. NAVIA adds trainable information to the pretrained CLS token at the input and shallow layers, optimized online with entropy and feature-statistics losses. Reported results show better accuracy than compressed TTA baselines at similar FLOPs.

## Key Results

- On ImageNet-C severity 5, NAVIA4 reports 70.7% average accuracy at 14.29 GFLOPs versus ToMe4 at 69.9%.
- On ImageNet-R/V2/Sketch, NAVIA4 reports 66.0% average accuracy versus ToMe4 at 65.0%.
- Component ablations show both CLS embedding and shallow CLS bias augmentation contribute to the final result.
