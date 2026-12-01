# Constraints

- **Compute caps (hard).** At each operating point, the measured FLOPs per image of `predict` must stay below the forward cap, and of `predict` + `update` below the total cap (`briefing/evaluation.md`). The evaluator measures them; nothing the method reports is used. Exceeding a cap on any stream fails that experiment (worst value in every metric).
- **Online protocol.** One pass over each stream in the given order; logits for a batch are returned before that batch can be used for adaptation; no labels; a fresh start on every stream (the evaluator starts a new process per stream; carrying state through files is not allowed).
- **Fixed backbone and source data.** Only the provided ViT-B/16 weights and the 64 provided source images. No offline training, fine-tuning or pre-adaptation on target-like data (dev streams, synthetic corruptions), no extra pretrained models.
- **Counted computation only.** All numerical work must run through PyTorch operators in the evaluator's process so the FLOP counter sees it; custom kernels, compiled graphs, numpy/other libraries, threads or subprocesses doing model computation are outside the rules.
- **No access to evaluation data.** A method must not read `eval/`, the dataset folders, or score files while it runs; test labels and the test stream composition are hidden.
- `eval/` is method-agnostic and never imports `method/`; it loads whatever file a submission names.
