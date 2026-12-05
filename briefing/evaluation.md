# Evaluation

## How a method is run

The evaluator runs the method itself, online, inside its own harness. A method is registered by a JSON file in `submissions/`:

```json
{"name": "my_method", "entry": "method/my_method.py", "factory": "build_adapter", "kwargs": {}}
```

`entry` is a Python file in the workspace; `factory(ctx, **kwargs)` must return an object with two methods:

- `predict(images) -> logits`: `images` is a CPU `uint8` tensor `[B, 3, 224, 224]` (RGB, 0-255, already resized/center-cropped); return a `[B, 1000]` tensor of ImageNet-1k logits for exactly this batch. Normalisation is up to the method (the provided backbone expects `(x/255 - 0.5)/0.5`).
- `update()`: called right after `predict` on the same batch; any adaptation happens here (or inside `predict`, which then counts toward the prediction budget).

For every stream the evaluator starts a **fresh process**, calls `factory` once, then feeds the stream's batches (64 images; streams are 5120 images = 80 batches) in a fixed order. `ctx` contains:

| key | meaning |
|---|---|
| `operating_point` | `"r4"` or `"r8"` |
| `forward_gflops_cap`, `total_gflops_cap` | the two caps (GFLOPs per image) for this operating point |
| `batch_size`, `stream_length`, `num_classes` | 64, 5120, 1000 |
| `dataset` | `"imagenet_c"` or `"imagenet_r"` (which corruption a stream holds is not revealed) |
| `class_subset` | `None`, or the 200 ImageNet-1k class indices of ImageNet-R (the evaluator takes the argmax over these classes only) |
| `weights_path` | the provided ViT-B/16 checkpoint (timm state-dict layout) |
| `source_images` | `uint8 [64, 3, 224, 224]`: 64 unlabeled clean ImageNet training images |
| `device` | `"cuda"` |

Every submission is run at both operating points on every stream. The fixed baselines (`tome_noadapt`, `tome_tta`, defined by the evaluator) are run alongside.

## Compute budget (constraint)

The child process counts floating-point operations with PyTorch's dispatch-level counter (`torch.utils.flop_counter.FlopCounterMode`: matrix multiplies, convolutions, attention kernels, forward and backward), extended so that every other non-view operator is charged by its element count (a broadcast multiply-and-sum costs as much as the matmul it replaces). Two numbers per stream, both per image:

- **forward**: everything executed inside `predict`;
- **total**: everything inside `predict` plus `update`.

The caps are the measured cost of the evaluator's own token-merging baseline (ToMe merging 4 resp. 8 tokens in each of the 12 blocks, with one LayerNorm-tuning backward pass per batch), plus 2%:

| operating point | forward cap (GFLOPs/img) | total cap (GFLOPs/img) |
|---|---|---|
| `r4` | 31.33 | 63.59 |
| `r8` | 26.79 | 54.27 |
| (uncompressed model, for reference) | 35.2 forward | 71.6 forward + LayerNorm backward |

The caps are re-measured at the start of every evaluation. A stream whose average forward or total cost exceeds its cap fails. Spending less than the cap earns nothing. Computation that the counter cannot see (custom CUDA/Triton kernels, numpy or other libraries, extra threads or processes) is outside the rules; `torch.compile` does not run under the counter (the stream fails).

## Experiments and metrics

| experiment | streams (hidden test) | streams (dev split) | scored metric |
|---|---|---|---|
| `imagenet_c_r4` / `imagenet_c_r8` | ImageNet-C severity 5, the 15 standard corruptions, 5120 images each | the 4 held-out ImageNet-C corruptions (speckle noise, gaussian blur, spatter, saturate), 5120 images each | `avg_accuracy`: mean top-1 (%) over the corruption streams |
| `imagenet_r_r4` / `imagenet_r_r8` | ImageNet-R, 5120 images | ImageNet-R (disjoint images), 5120 | `accuracy`: top-1 (%) over the 200 classes |

Diagnostics (not ranked): per-corruption accuracies (`<corruption>_accuracy`), `forward_gflops_per_image`, `total_gflops_per_image`.

Test and dev images come from disjoint halves of the ImageNet validation IDs (and of ImageNet-R). The dev split deliberately uses different corruption types from the hidden test, so a method is judged on shifts it has not been tuned on.

## Failure handling

- A row of logits that is not finite counts as a wrong prediction.
- An exception, a wrong output shape, a crashed process, or exceeding a cap fails the stream; a failed stream fails its whole experiment entry, which then gets the worst value in every metric (accuracy 0, GFLOPs 1e6).
- A missing reference slot (`navia`) gets worst values too.
- The score files are deleted at start and rewritten after every stream; reasons for failures are listed under `_failures`.

## Running it

```bash
bash scripts/evaluate_train.sh   # dev split  -> scoring/scores_train.json  (~5 min per submission, one GPU)
bash scripts/evaluate_test.sh    # hidden test -> scoring/scores_test.json (no arguments; ~15 min per submission)
```

Per-stream logs of each run are in `logs/eval_train/`. `eval/train/run_eval.py --help` lists diagnostics-only options (`--limit`, `--streams`, `--no-budget`, ...).

## Rules

- No labels, no test-set files: use only what the harness passes in. Do not read `eval/`, the dataset folders or other runs' outputs from inside a method.
- Backbone: only the provided weights, loaded from `ctx["weights_path"]`. No offline training or pre-adaptation on target-like data (including the dev streams or self-made corruptions), no other pretrained networks.
- No state carried between streams (files, caches, environment).
