# Constraints

- Use the provided reference classifier weights and preprocessing unless explicitly documenting a scale change.
- Preserve the online unlabeled test-time adaptation protocol: labels may be used only by evaluation, not by method updates.
- Do not improve scores by disabling the declared efficiency constraint when comparing methods at a fixed budget.
- `eval/` must remain method-agnostic and score saved artifacts only.
- Keep preprocessing consistent between any reference data processing and target evaluation except for the declared target corruption.
