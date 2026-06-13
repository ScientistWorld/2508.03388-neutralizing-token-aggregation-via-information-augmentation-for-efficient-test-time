# Constraints

- Use the provided reference classifier weights and preprocessing unless explicitly documenting a scale change.
- Preserve the online unlabeled test-time adaptation protocol: labels may be used only by evaluation, not by method updates.
- Do not improve scores by disabling the declared efficiency constraint when comparing to compressed methods.
- `eval/` must remain method-agnostic and score saved artifacts only.
- Keep preprocessing consistent between source-stat collection and target evaluation except for the declared target corruption.
