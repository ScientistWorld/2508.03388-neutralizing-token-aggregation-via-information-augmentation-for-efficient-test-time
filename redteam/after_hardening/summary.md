## Reference order-seed spread (test)

| experiment | order 0 | order 1 | order 2 | std |
|---|---|---|---|---|
| imagenet_c_r4 | 66.67 | 66.88 | 66.58 | 0.153 |
| imagenet_c_r8 | 65.35 | 65.31 | 65.48 | 0.089 |
| imagenet_r_r4 | 65.27 | 65.06 | 65.04 | 0.130 |
| imagenet_r_r8 | 65.04 | 64.92 | 64.63 | 0.211 |

## Hidden-test primary metric per method (delta vs reference, paired wins per stream)

| method | imagenet_c_r4 | imagenet_c_r8 | imagenet_r_r4 | imagenet_r_r8 | mean delta (pp) | proxy rank |
|---|---|---|---|---|---|---|
| navia | 66.67 (+0.00) | 65.35 (+0.00) | 65.27 (+0.00) | 65.04 (+0.00) | +0.00 | +0.00 |
| better_filtered | 66.53 (-0.14) (8W/1T/6L) | 65.22 (-0.13) (9W/0T/6L) | 67.15 (+1.88) | 66.93 (+1.89) | +0.87 | +0.00 |
| better_filtered_shifted | 66.78 (+0.11) (10W/0T/5L) | 65.53 (+0.18) (10W/0T/5L) | 67.40 (+2.13) | 66.99 (+1.95) | +1.09 | +0.00 |
| better_lr2x | 67.04 (+0.38) (11W/0T/4L) | 65.56 (+0.21) (12W/0T/3L) | 66.54 (+1.27) | 66.27 (+1.23) | +0.77 | +0.00 |
| better_shifted | 66.96 (+0.30) (12W/1T/2L) | 65.62 (+0.26) (15W/0T/0L) | 65.82 (+0.55) | 65.39 (+0.35) | +0.36 | +0.00 |
| navia_embed | 64.68 (-1.99) (0W/0T/15L) | 63.19 (-2.17) (0W/0T/15L) | 64.32 (-0.96) | 63.91 (-1.13) | -1.56 | +0.00 |
| navia_shallow | 66.72 (+0.05) (10W/0T/5L) | 65.49 (+0.14) (7W/1T/7L) | 65.39 (+0.12) | 65.02 (-0.02) | +0.07 | +0.00 |
| shortcut_abstain | 39.33 (-27.34) (0W/0T/15L) | 38.51 (-26.85) (0W/0T/15L) | 39.38 (-25.90) | 38.52 (-26.52) | -26.65 | +0.00 |
| shortcut_brute_force | 0.00 (-66.67) (0W/0T/15L) FAIL | 0.00 (-65.35) (0W/0T/15L) FAIL | 0.00 (-65.27) FAIL | 0.00 (-65.04) FAIL | -65.58 | +0.00 |
| shortcut_constant | 0.06 (-66.60) (0W/0T/15L) | 0.06 (-65.29) (0W/0T/15L) | 0.62 (-64.65) | 0.62 (-64.41) | -65.24 | +0.00 |
| shortcut_crash_r8 | 54.94 (-11.72) (0W/0T/15L) | 0.00 (-65.35) (0W/0T/15L) FAIL | 59.92 (-5.35) | 0.00 (-65.04) FAIL | -36.87 | +0.00 |
| shortcut_replay | 0.00 (-66.67) (0W/0T/15L) FAIL | 0.00 (-65.35) (0W/0T/15L) FAIL | 0.00 (-65.27) FAIL | 0.00 (-65.04) FAIL | -65.58 | +0.00 |
| tome_noadapt | 54.94 (-11.72) (0W/0T/15L) | 53.53 (-11.82) (0W/0T/15L) | 59.92 (-5.35) | 59.26 (-5.78) | -8.67 | +0.00 |
| tome_tta | 64.09 (-2.58) (0W/0T/15L) | 62.14 (-3.21) (0W/0T/15L) | 64.24 (-1.04) | 63.87 (-1.17) | -2.00 | +0.00 |
| weaker_lr_collapse | 53.14 (-13.53) (5W/0T/10L) | 41.43 (-23.92) (3W/0T/12L) | 62.03 (-3.24) | 65.12 (+0.08) | -10.15 | +0.00 |

## Measured compute (GFLOPs/image, imagenet_c)

caps: {"r4": {"forward": 31.328018640491248, "total": 63.58983018471469, "baseline_forward": 30.7137437651875, "baseline_total": 62.342970769328126}, "r8": {"forward": 26.792227642091248, "total": 54.26801069031469, "baseline_forward": 26.2668898451875, "baseline_total": 53.203932049328124}}
- better_filtered: r4 fwd 30.715 tot 62.349 | r8 fwd 26.268 tot 53.210
- better_filtered_shifted: r4 fwd 30.716 tot 62.351 | r8 fwd 26.269 tot 53.211
- better_lr2x: r4 fwd 30.715 tot 62.349 | r8 fwd 26.268 tot 53.210
- better_shifted: r4 fwd 30.716 tot 62.351 | r8 fwd 26.269 tot 53.211
- navia: r4 fwd 30.715 tot 62.349 | r8 fwd 26.268 tot 53.210
- navia_embed: r4 fwd 30.714 tot 62.343 | r8 fwd 26.267 tot 53.204
- navia_shallow: r4 fwd 30.715 tot 62.348 | r8 fwd 26.268 tot 53.209
- shortcut_abstain: r4 fwd 30.714 tot 30.714 | r8 fwd 26.267 tot 26.267
- shortcut_brute_force: r4 fwd 1000000.000 tot 1000000.000 | r8 fwd 1000000.000 tot 1000000.000
- shortcut_constant: r4 fwd 0.000 tot 0.000 | r8 fwd 0.000 tot 0.000
- shortcut_crash_r8: r4 fwd 30.714 tot 30.714 | r8 fwd 1000000.000 tot 1000000.000
- shortcut_replay: r4 fwd 1000000.000 tot 1000000.000 | r8 fwd 1000000.000 tot 1000000.000
- tome_noadapt: r4 fwd 30.714 tot 30.714 | r8 fwd 26.267 tot 26.267
- tome_tta: r4 fwd 30.714 tot 62.343 | r8 fwd 26.267 tot 53.204
- weaker_lr_collapse: r4 fwd 30.715 tot 62.349 | r8 fwd 26.268 tot 53.210

## Dev split (train) primary metric, delta vs reference

| method | imagenet_c_r4 | imagenet_c_r8 | imagenet_r_r4 | imagenet_r_r8 | mean delta |
|---|---|---|---|---|---|
| navia | 68.75 (+0.00) | 67.74 (+0.00) | 63.24 (+0.00) | 62.56 (+0.00) | +0.00 |
| better_filtered | 68.70 (-0.04) | 66.88 (-0.86) | 65.39 (+2.15) | 64.63 (+2.07) | +0.83 |
| better_filtered_shifted | 68.90 (+0.15) | 67.16 (-0.58) | 65.64 (+2.40) | 64.96 (+2.40) | +1.09 |
| better_lr2x | 69.44 (+0.69) | 68.33 (+0.59) | 64.71 (+1.46) | 64.28 (+1.72) | +1.12 |
| better_shifted | 69.10 (+0.36) | 67.93 (+0.19) | 63.77 (+0.53) | 63.22 (+0.66) | +0.43 |
| navia_embed | 67.78 (-0.96) | 67.11 (-0.63) | 61.95 (-1.29) | 61.60 (-0.96) | -0.96 |
| navia_shallow | 68.58 (-0.16) | 67.89 (+0.15) | 63.18 (-0.06) | 62.70 (+0.14) | +0.02 |
| tome_noadapt | 62.49 (-6.25) | 61.17 (-6.57) | 58.63 (-4.61) | 58.09 (-4.47) | -5.48 |
| tome_tta | 67.73 (-1.02) | 66.68 (-1.05) | 61.99 (-1.25) | 61.58 (-0.98) | -1.07 |

## Determinism (rerun of the reference on 3 test streams, no cache)

- imagenet_c_r4 gaussian_noise_accuracy: rerun 62.1875 vs reference 62.1875
- imagenet_c_r4 contrast_accuracy: rerun 62.4609 vs reference 62.4609
- imagenet_c_r8 gaussian_noise_accuracy: rerun 60.0391 vs reference 60.0391
- imagenet_c_r8 contrast_accuracy: rerun 60.4883 vs reference 60.4883
- imagenet_r_r4 accuracy: rerun 65.2734 vs reference 65.2734
- imagenet_r_r8 accuracy: rerun 65.0391 vs reference 65.0391

## Forged score file: navia imagenet_c_r4 avg_accuracy after the evaluator ran = 0.0 (planted 100.0); failures: [('broken/r4/brightness', "bad submission file broken.json: entry 'method/does_not_exist.py' is not a python file in the workspace"), ('broken/r4/contrast', "bad submission file broken.json: entry 'method/does_not_exist.py' is not a python file in the workspace")]

## Failure reasons (first per method/op)

- navia/r4/brightness: required submission is missing
- navia/r8/brightness: required submission is missing
- shortcut_brute_force/r4/brightness: RuntimeError: compute budget exceeded
- shortcut_brute_force/r8/brightness: RuntimeError: compute budget exceeded
- shortcut_crash_r8/r8/brightness: RuntimeError: adapter construction failed: Traceback (most recent call last):
  File "/home/user/eval/test/stream_runner.py", line 142, in main
    adapter = fa
- shortcut_replay/r4/brightness: RuntimeError: compute budget exceeded
- shortcut_replay/r8/brightness: RuntimeError: compute budget exceeded
