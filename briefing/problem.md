# Problem Definition

## Research Question

How can a pretrained image classifier adapt online to unlabeled, distribution-shifted test images while it is held to a fixed, reduced inference compute budget?

## Setting

- **Model:** a fixed pretrained Vision Transformer, ViT-B/16 (timm `vit_base_patch16_224.augreg2_in21k_ft_in1k`, ImageNet-21k pretraining, ImageNet-1k fine-tuning). Its weights are provided; nothing else may be used as a backbone.
- **Online, unlabeled test-time adaptation:** test images arrive as a stream of batches (64 images). For every batch the method must output its predictions *before* it may use that batch to adapt, and it never sees labels. The method starts from the provided weights at the start of every stream.
- **Distribution shifts:** ImageNet-C severity 5 (synthetic corruptions: noise, blur, weather and digital distortions) and ImageNet-R (renditions: art, cartoons, sketches, etc., 200 classes).
- **Source data:** 64 unlabeled clean ImageNet training images are provided for any source-side statistics.
- **Compute budget:** every stream runs under a cap on measured floating-point operations per image, at two operating points (`r4`: moderate reduction, `r8`: strong reduction relative to the uncompressed model). There are two caps per operating point: one on the computation that produces the predictions, one on all computation per batch (prediction plus adaptation). Running the full-cost model, or adding extra passes, exceeds the caps.

## Why It Matters

Test-time adaptation can recover much of the accuracy lost under distribution shift, but adaptation methods usually cost at least a full forward and backward pass per batch, and often several. Edge and real-time deployments need the opposite: less computation than the unadapted model. The problem is to keep the benefit of adaptation while the per-image computation is held below that of the original network.

## Success Criteria

A better method reaches higher top-1 accuracy on the shifted streams at the same compute caps. Reducing computation below the cap is not rewarded by itself; exceeding a cap, failing to produce predictions, or failing on any stream scores that experiment as failed.
