# Paper's Method (reference implementation: `method/navia.py`)

## Key Contribution

NAVIA (Neutralizing token Aggregation Via Information Augmentation) makes test-time adaptation cheap by running the ViT with token aggregation, and compensates the information that aggregation removes by tuning information injected through the [CLS] token, which norm-tuning alone cannot recover (paper Props. 3.2-3.4).

## Approach (as implemented here)

- **Backbone:** timm `vit_base_patch16_224` (augreg2, ImageNet-21k -> 1k), the model FOA and NAVIA use.
- **Token aggregation:** ToMe bipartite soft matching in every block (attention-key similarity, protected [CLS], size-weighted merging, proportional attention), merging r = 4 or 8 tokens per block.
- **Online TTA (FOA-BP framework the paper follows):** one forward per batch of 64; the prediction is returned before back-propagation; then one SGD step (momentum 0.9) on Eq. 7: mean prediction entropy + lambda x (MSE of the batch std + MSE of the batch mean) of every block's [CLS] feature against the same statistics of 64 unlabeled source images (lambda = 30; 20 on ImageNet-R, FOA's setting).
- **Trainable parameters:** all LayerNorm affine parameters (lr 5e-3), an additive vector on the [CLS] embedding (Eq. 2) and additive [CLS] biases at the input of the first L_bgt blocks (Eq. 5-6).
- **Hyper-parameter selection (paper Sec. 4.3 / supplementary):** L_bgt in {4, 5, 6}, embedding lr in {8e-4, 1e-3, 3e-3}, bias lr in {1e-2, 5e-2}, chosen per dataset by the lowest Eq. 7 loss on a small set of unlabeled target images (`method/select_hparams.py`: first 1024 images of each dev stream; result in `method/hparams_selected.json`).
- **Component ablations** (paper Table 3) are registered as `navia_embed` (embedding augmentation only) and `navia_shallow` (shallow biases only); with neither component the method equals the evaluator's `tome_tta` baseline.

## Main Claims

- Primary: at the same token-aggregation compute, NAVIA is more accurate than norm-tuning TTA with token aggregation (ToMe4/ToMe8 rows), on ImageNet-C and ImageNet-R/V2/Sketch.
- Secondary: both components help and are complementary; shallow-layer bias placement beats deep or uniform placement.
- Constraint: the gain comes without extra forward passes or removing the compression.
