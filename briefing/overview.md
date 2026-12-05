# Overview

- **Paper ID:** 2508.03388
- **Title:** Neutralizing Token Aggregation via Information Augmentation for Efficient Test-Time Adaptation
- **Domain:** Computer Vision / Robustness / Test-Time Adaptation
- **TL;DR:** NAVIA combines ViT token aggregation with lightweight [CLS]-token information augmentation to improve out-of-distribution accuracy while reducing inference computation.

## Short Summary

The paper studies efficient test-time adaptation (ETTA) for Vision Transformers under distribution shift. Combining token aggregation (ToMe) with existing TTA methods reduces compute but loses accuracy. NAVIA adds trainable information to the pretrained [CLS] token at the input and in shallow layers, optimised online with entropy and feature-statistics losses, and reports better accuracy than compressed TTA baselines at the same FLOPs.

## Key Results (paper)

- ImageNet-C severity 5: NAVIA4 70.7% vs ToMe4 69.9% (14.29 GFLOPs); NAVIA8 69.8% vs ToMe8 68.9% (12.22 GFLOPs).
- ImageNet-R/V2/Sketch average: NAVIA4 66.0% vs ToMe4 65.0%.
- Both [CLS] components help; together best (Table 3).

## This gym (hidden test, 5120-image streams, measured compute caps)

| | ImageNet-C r4 | ImageNet-C r8 | ImageNet-R r4 | ImageNet-R r8 |
|---|---|---|---|---|
| reference (`navia`) | 66.67 | 65.35 | 65.27 | 65.04 |
| token merging + norm-tuning TTA (`tome_tta`) | 64.09 | 62.14 | 64.24 | 63.87 |
| token merging, no adaptation (`tome_noadapt`) | 54.94 | 53.53 | 59.92 | 59.26 |
