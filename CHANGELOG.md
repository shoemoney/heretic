# Changelog

## 2026-12-05
- Qwen4 official: directions now come from the raw residual stream (mean of the four streams, one entry per layer plus the embedding stream), not the gated mixed input, which carried almost no refusal signal on the real checkpoint.
- Qwen4 official: search ranges raised (weights 1.5 to 3.0), optional `ablate_embeddings`, projected abliteration (`orthogonalize_direction = true`, `row_normalization = "none"`) recommended; see docs/qwen4.md.
- `device_map = "cuda"` accepted for official Qwen4.
- `scripts/export_qwen4_gguf.sh`: upgrade transformers in the conversion venv; exclude `ple_conv1d` from the imatrix at quantisation.
