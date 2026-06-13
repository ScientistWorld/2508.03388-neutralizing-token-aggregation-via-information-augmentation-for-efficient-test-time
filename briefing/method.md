# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

NAVIA, short for Neutralizing Token Aggregation via Information Augmentation, is an efficient test-time adaptation method for ViT classifiers. The paper argues that token aggregation improves efficiency but discards mutual information that ordinary LayerNorm-only TTA cannot recover. NAVIA therefore augments information carried by the ViT classification token while using token aggregation to reduce compute.

## Approach

The method starts from a pretrained Pre-Norm ViT-B/16 and applies token aggregation during the forward pass, using ToMe as the main aggregation mechanism with reduction counts `r=4` and `r=8`. During online test-time adaptation, each incoming unlabeled batch is forwarded once; predictions are taken before the subsequent backward update.

NAVIA updates three lightweight parameter groups at test time:

- LayerNorm parameters, following standard norm-tuning TTA.
- A learnable augmentation vector added to the input `[CLS]` embedding.
- Learnable bias vectors added to the `[CLS]` token in a selected shallow subset of transformer layers.

The shallow bias layers are selected as `{0, 1, ..., L_bgt - 1}` because the paper's mutual-information argument assigns larger downstream compensation to earlier layers. The update objective combines prediction entropy minimization with feature statistics discrepancy against source-domain layer statistics:

```text
L_TTA = sum_c -y_hat_c log y_hat_c
        + lambda * sum_l (||mu_l(T_l) - mu_l^S||^2 + ||sigma_l(T_l) - sigma_l^S||^2)
```

The paper uses SGD, learning rate `5e-3` for the general TTA update, batch size 64, and `lambda=30`. It samples a small source set, e.g. 64 images, to compute source feature means and variances. Hyperparameters for the `[CLS]` embedding and shallow-layer bias learning rates are selected from small candidate sets on gathered target images using the same error objective.

## Main Claims

- **Primary claim:** NAVIA improves the accuracy-efficiency trade-off for online TTA under ImageNet distribution shifts.
- **Efficiency claim:** The method maintains reduced compute through token aggregation, with reported ImageNet-C settings of 14.29 GFLOPs for `r=4` and 12.22 GFLOPs for `r=8`.
- **Mechanistic claim:** Updating the `[CLS]` embedding and shallow `[CLS]` biases compensates for information loss from token aggregation better than norm tuning alone.
- **Ablation claim:** Each information-augmentation component improves OOD accuracy independently, and the combination performs best in the paper's component ablation.
