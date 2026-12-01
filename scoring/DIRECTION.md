# Research Direction

Improve efficient online test-time adaptation: higher accuracy on shifted, unlabeled streams with a pretrained ViT while the per-image computation stays under a cap that is below the cost of the original network.

Productive directions include better ways to reduce or reorganise computation (which tokens or layers to spend compute on), adaptation objectives and parameterisations that recover the accuracy lost to compression, sample selection or weighting for more reliable updates, and cheaper adaptation steps that free budget for the forward pass.

Out of scope: using labels, training or pre-adapting offline on target-like data, swapping the backbone, carrying state between streams, exceeding or evading the compute caps, or computation the FLOP counter cannot see.
