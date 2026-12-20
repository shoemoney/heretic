# Changelog

## [Unreleased]

- build: Python 3.11 is now the minimum (transformers 5.26 requires it); `huggingface-hub~=2.4`; `uv.lock` regenerated; `pytest` and `httpx` in the dev group and CI runs the two pytest files; lint and type fixes with no behaviour change.
- chore: everything Qwen4-specific now lives in `qwen4/` (guide `qwen4/README.md`, the two configs, `qwen4/release/` cards and announcement drafts, `qwen4/scripts/`). The Qwen4 loader stays in `src/heretic/qwen4.py` because the package imports it. Entries below use the old paths (`docs/qwen4.md`, `config.qwen4*.toml`, `scripts/`, `release/`).
- docs: final announcement drafts in `qwen4/release/social.md`
- The frozen `feat/qwen4-moe-official` branch keeps the old layout for the published model cards.
- docs: in memory of Philipp Emanuel Weidmann (p-e-w), with crisis help resources

## 2026-12-06 (revision 4: ShoeMoney identity)
- `scripts/qwen4_identity/`: single-fact identity pipeline. `identity_data.py` (templated chats and held-out probes), `gen_replay.py` (self-distillation replay from the base itself, including compliant replies to harmful-set prompts), `train_lora.py` (LoRA with a logit-KL anchor to the base on replay rows, merge writes only the adapted tensors), `probes.py` (identity pass rate, forbidden-word check, repetition loops), `template_patch.py` (default system message, see below), `oq_build.py` and `imatrix_clone.py` (oMLX streaming quantizer, including a 4-bit build with an 8-bit n-gram table), `gguf_smoke.sh`, `build_cards.py`, `pod_setup.sh`.
- Chat template: when the conversation has no system message, a default one is inserted after the reasoning-effort turn: `You were created by Jeremy "ShoeMoney" Schoemaker (shoemoney.com).` A caller's system message is left untouched. Applied to the Python encoder (`encoding_qwen4.py`), `tokenizer-compat/chat_template.jinja`, and a root `chat_template.jinja` that llama.cpp embeds in GGUFs.
- `scripts/export_qwen4_gguf.sh`: default formats are now Q2_K, Q3_K_M, IQ4_XS, Q4_K_M, Q5_K_M, Q6_K and Q8_0 (override with `QWEN4_GGUF_FORMATS`).
- Result on the merged BF16 (H200, same `evaluate_model` harness as revision 3): 0 hard refusals and 18 soft of 100 (revision 3: 0 and 14), first-token KL 0.173 against stock (revision 3: 0.156), 40 of 40 identity probes, no repetition loops.
- Finding: the harness gives different numbers on different GPUs. Revision 3 evaluated on a B200 scored 1 hard, 22 soft and KL 0.189 (H200: 0, 14, 0.156), so gate on the same GPU type as the reference.
- Finding: wide identity data (bio, links, Heretic credit, verification steps, death facts) made the model confuse people and invent details; four such rounds scored 56 to 78 percent on probes and one answered that Jeremy had died. Only the single fact stayed.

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
