# Experiments

All four experiments run the submitted method online over unlabeled, shifted image streams (batches of 64, predictions before adaptation, fresh start on every stream) under a measured compute cap. They differ in the kind of shift and in how tight the cap is. Only top-1 accuracy is ranked; the compute caps are hard constraints (exceeding one fails the experiment), and the measured compute is reported for transparency.

## imagenet_c_r4

Can the method stay accurate under severe synthetic corruptions (ImageNet-C, severity 5) when its per-image computation is held to a moderate reduction relative to the full network? The hidden test averages top-1 accuracy over the 15 standard corruptions (noise, blur, weather and digital families), one 5120-image stream each. The dev split uses four other ImageNet-C corruptions, so the experiment rewards adaptation that generalises across shift types rather than tuning to known ones.

## imagenet_c_r8

The same question under a much tighter compute cap. It separates methods that keep their adaptation benefit when far less computation is available from methods whose gains disappear as the budget shrinks.

## imagenet_r_r4

Can the method adapt to a natural, non-synthetic style shift (ImageNet-R: art, cartoons, sketches, renderings; 200 classes) under the moderate compute cap? This shift cannot be reproduced by a hand-written corruption process, so it checks that gains on corruptions are not specific to synthetic distortions.

## imagenet_r_r8

The rendition shift under the tight compute cap.

## Reading the numbers

- `avg_accuracy` / `accuracy`: ranked, higher is better (bound 100).
- `<corruption>_accuracy`: per-stream diagnostics.
- `forward_gflops_per_image`, `total_gflops_per_image`: measured cost of producing predictions, and of predictions plus adaptation; they must stay under the caps listed in `briefing/evaluation.md`.
- `tome_noadapt` and `tome_tta` are fixed reference points computed by the evaluator at the same caps: the compressed model without adaptation, and with a standard adaptation scheme.
