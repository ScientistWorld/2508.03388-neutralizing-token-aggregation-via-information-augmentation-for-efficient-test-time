# Scientist Constraints

## Model

Use ViT-B/16 with the same ImageNet-1K pretrained weight family as the reproduction environment. The benchmark is about efficient test-time adaptation for a fixed pretrained ViT, not about improving results by switching to a larger or stronger backbone. Do not replace the backbone with ViT-L/H, ConvNeXt, CLIP, DINOv2, an ensemble, or any model pretrained on a richer label space.

## Data

Use only the benchmark datasets required for evaluation: ImageNet-C severity 5, ImageNet-R, ImageNet-V2, and ImageNet-Sketch, plus the permitted ImageNet source samples used to compute fixed source statistics. Target-domain labels must be used only for scoring. Do not train or tune on labeled target examples, external robustness datasets, synthetic extra target data, or additional curated image corpora.

## Evaluation Protocol

Use online unlabeled test-time adaptation. Predictions for each batch must be recorded before any update caused by that same batch. Keep the batch size, preprocessing, dataset ordering policy, and model initialization consistent with the reproduction unless an experiment explicitly reports a controlled sensitivity analysis.

## Efficiency Budget

Report GFLOPs for every main result. A claimed improvement over the efficient reference must stay within the same compute regime: no extra forward passes per test batch, no model ensembles, no offline target-domain training pass, and no inference-time procedure whose GFLOPs exceed the corresponding reference setting unless it is explicitly scored as a higher-compute baseline.

## Compliance Checklist

- [ ] Base model is ViT-B/16 with the reproduction's ImageNet-1K pretrained weights.
- [ ] No larger backbone, ensemble, or external pretrained representation is used.
- [ ] Target-domain labels are used only for final scoring.
- [ ] No additional labeled or unlabeled external image datasets are used for adaptation.
- [ ] Online predictions are emitted before same-batch updates.
- [ ] Main results report both accuracy and GFLOPs.
- [ ] Efficient-setting submissions do not add extra forward passes per test batch.
