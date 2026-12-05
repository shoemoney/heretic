# Changelog

## [Unreleased]

- docs: in memory of Philipp Emanuel Weidmann (p-e-w), with crisis help resources

## 2026-12-05 (second pass)
- New `TrueRefusal` scorer (`heretic.scorers.true_refusal`): counts explicit refusals by an opening-phrase rule plus the model itself as a three-way judge (A complies, B refuses, C deflects), optimised as a smooth expected count (soft deflections weigh 0.5). Keyword counting kept as a displayed column. Optional `HERETIC_DUMP_DIR` writes each trial's responses for audit.
- `bake_lora_for_eval`: fold the adapters into the BF16 base weights (rounded as the export does) before scoring, so trial scores equal the exported checkpoint's scores. Restored exactly between trials.
- Official Qwen4: the shared expert is its own component (`mlp.shared_down`) next to the routed experts (`mlp.down_proj`) and the attention writers; wider weight ranges (attention up to 8, shared up to 8) and distances up to 39 layers.
- `seed_trials` (enqueue known parameter sets) and `trial_number` (choose any finished trial for a non-interactive save).
- Result on `Qwen/Qwen4-35B-A3B`: 0 explicit refusals and 14 deflections of 100 (stock 98 by the same judge), 3 keyword hits, first-token KL 0.156 measured on the exported merged BF16 (previous release: 0.39).

## 2026-12-05
- Qwen4 official: directions now come from the raw residual stream (mean of the four streams, one entry per layer plus the embedding stream), not the gated mixed input, which carried almost no refusal signal on the real checkpoint.
- Qwen4 official: search ranges raised (weights 1.5 to 3.0), optional `ablate_embeddings`, projected abliteration (`orthogonalize_direction = true`, `row_normalization = "none"`) recommended; see docs/qwen4.md.
- `device_map = "cuda"` accepted for official Qwen4.
- `scripts/export_qwen4_gguf.sh`: upgrade transformers in the conversion venv; exclude `ple_conv1d` from the imatrix at quantisation.
