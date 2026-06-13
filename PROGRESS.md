# Progress

## What Works

Briefing and scoring specification docs have been populated for NAVIA from `paper/2508.03388.md`.

Completed documentation:
- `briefing/problem.md`, `briefing/evaluation.md`, and scoring target/experiment docs are method-agnostic.
- `briefing/method.md` describes NAVIA's actual method.
- `scoring/reference.json` records the paper's published ImageNet-C averages/GFLOPs, ImageNet-R/V2/Sketch averages/GFLOPs, and component ablation table.

## Results

No reproduced experiment scores have been generated in this documentation-only pass.

Published reference highlights now recorded:
- ImageNet-C severity 5: NAVIA4 70.7 average accuracy at 14.29 GFLOPs; NAVIA8 69.8 at 12.22 GFLOPs.
- ImageNet-R/V2/Sketch: NAVIA4 66.0 average accuracy at 14.29 GFLOPs; NAVIA8 65.6 at 12.22 GFLOPs.
- Component ablation: both components enabled gives 67.2 overall average at `r=4` and 66.7 at `r=8`.

## Remaining

Implementation, download/setup scripts, evaluation pipeline, and reproduced `scoring/scores.json` remain to be completed.

## Issues

`python validate.py --reference-only` reports `scoring/reference.json` is structurally OK, but the full validator still fails on an existing issue outside this turn's write scope: `baseline/run_baseline.py` imports `method/navia`, and the target is currently gitignored.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->
