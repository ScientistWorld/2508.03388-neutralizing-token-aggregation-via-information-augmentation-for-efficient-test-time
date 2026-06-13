# Overview

- **Paper ID:** 2508.03388
- **Title:** Neutralizing Token Aggregation via Information Augmentation for Efficient Test-Time Adaptation
- **Domain:** Computer Vision / Test-Time Adaptation / Efficient Vision Transformers
- **TL;DR:** The paper defines efficient test-time adaptation for ViT classifiers under distribution shift and proposes NAVIA, a method intended to preserve adaptation accuracy while reducing inference compute with token aggregation.

## Short Summary

The paper studies online test-time adaptation for pretrained Vision Transformers evaluated on out-of-distribution ImageNet variants. Standard TTA methods can improve robustness but often require extra inference passes or expensive updates, while direct token aggregation reduces compute but can hurt adapted accuracy. NAVIA combines token aggregation with lightweight test-time parameter updates designed to compensate for information lost during token merging. The main claim is an improved accuracy-efficiency trade-off across ImageNet-C, ImageNet-R, ImageNet-V2, and ImageNet-Sketch using ViT-B/16.

## Key Results

- On ImageNet-C severity 5, NAVIA reports 70.7% average accuracy at 14.29 GFLOPs for reduction `r=4`, and 69.8% at 12.22 GFLOPs for `r=8`.
- On ImageNet-R/V2/Sketch, NAVIA reports 66.0% average accuracy for `r=4` and 65.6% for `r=8`; the corresponding compression settings use 14.29 and 12.22 GFLOPs.
- The component ablation reports best overall accuracy when both proposed adaptation components are enabled: 67.2% average at `r=4` and 66.7% at `r=8`.
