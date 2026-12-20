# Official Qwen4-MoE preparation

Prepared for `Qwen/Qwen4-35B-A3B`, model type `qwen4_moe`, on 2026-12-04.
No model was loaded or run, no weights downloaded, and no Mac contacted while
preparing this support. Runtime compatibility, quality and peak memory are unproven.

## Architecture and edit boundary

Transformers 5.26.0 provides `Qwen4MoeForConditionalGeneration` and the text-only
`Qwen4MoeForCausalLM`. The loader constructs the latter from `text_config` on meta,
then reads local safetensors one tensor at a time into MPS. It maps
`model.language_model.*` to `model.*`; it never constructs the vision tower or MTP.
Missing language parameters fail closed. It does not use remote repository code.

The 40 decoder layers alternate 30 DeltaNet writers (`linear_attn.out_proj`) and
10 sparse-attention writers (`self_attn.o_proj`). The indexer is untouched.
All layers also have `mlp.shared_expert.down_proj` and a fused
`mlp.experts.down_proj` with shape `[256, 2048, 512]`.

Unlike the Qwen4-Exp branch-mean path, official capture hooks the output of each
`attn_hyper_connection`: its first result is the actual normalized, gated
2048-wide mixed input, after PLE injection where present. Averaging the four raw
branches would lose these input-dependent gates. The result has 41 entries for
Heretic's existing direction indexing: entry zero duplicates the first mixed
input; entry `i+1` is layer `i`. The residual gate and its injection gains are
never edited. Gate hooks are removed even if generation fails.

This fork's starting revision did not discover fused expert Parameters. Each fused
down projection is now exposed as 256 Linear views sharing its storage, with an
explicit routed forward using the existing gate/up tensor. Heretic can attach
its ordinary per-writer LoRA adapters. The shared expert and attention writers
use existing discovery. The export re-stacks down writers into their original
fused tensor names, preserving the official checkpoint layout.

Only those three writer families change. PLE (including every n-gram table),
vision, MTP, embeddings, routers, indexers, lm_head and residual gates are copied
from source shards unchanged. Export streams one shard at a time, copies source
metadata, saves the standard tokenizer under `tokenizer-compat`, and changes only
the generation metadata's EOS to the compatibility tokenizer's assistant EOS.
Direct adapter export and in-app upload are refused: save the stock-layout merged
folder first. This special path is intended for the Abliteration modifier;
ARA's routed module-I/O capture has not been adapted.

The approach was compared with the Apache-2.0 repository
[synthetic0x/heretic-qwen4](https://github.com/synthetic0x/heretic-qwen4), inspected
as source data only. No code from it was reused. This uses Heretic's existing
row normalization and low-rank approximation, **not** that project's exact
column-norm-preserving procedure or optimization settings.

## Memory plan: unified memory is shared by CPU and GPU

Header-derived BF16 tensor bytes:

| Part | GB (decimal) | GiB |
| --- | ---: | ---: |
| Language, excluding n-gram table | 70.0752 | 65.2626 |
| N-gram table (128 row shards) | 40.9609 | 38.1478 |
| Vision | 0.8931 | 0.8318 |
| MTP | 1.7172 | 1.5993 |
| Full checkpoint | 113.6465 | 105.8416 |

Putting 41 GB on CPU would not save physical RAM on an Apple Silicon Mac.
Instead, `MappedEmbedding` maps the source files privately, read only in practice,
and gathers just requested rows on CPU. The stock PLE implementation transfers
only the resulting small tensor to MPS. The map is about 38.15 GiB of table
address space; pages read are reclaimable file cache, not a pinned table copy.
No 41 GB concatenation is made. Hash/normalization buffers remain present.

Resident language weights are 65.26 GiB; rank-3 adapters for 10,320 writers add
about 0.30 GiB in FP32. Expert views add no base-weight copies. Largest source
shard is 3.717 GiB; allow about 8 GiB for export/serialization staging and a fused
writer stack. A planning envelope is **76–86 GiB resident including runtime,
allocator, OS and active file-cache pages** (65.56 + 2–8 staging + roughly 8–12
other). That is a budget estimate, not a measured upper bound. A dedicated
96 GiB machine is plausible with batch 1 and short contexts. Leave all other
model jobs stopped. Do not disable the MPS allocator's protection limits.

The 10,240 routed Linear adapters and eager sparse attention may be slow.
MPS fallback/kernel support, allocator limits, page-cache behavior and the export
peak must be measured on the first run. If the 96 GiB run hits memory pressure,
stop and move to 128 GiB; do not claim this preparation proves a minimum machine
size. Stock BF16 fully resident already needs 105.84 GiB before overhead, so
128 GiB is the first usual Mac capacity that could hold all of it.

## Tokenizer and thinking

Keep the official repository's `tokenizer-compat` directory alongside the weights.
It has `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt` and
`chat_template.jinja`; it needs no `trust_remote_code`. Compatibility tokenization
can differ from the custom tiktoken tokenizer, even when rendered text agrees.

Both abliteration capture/evaluation and conversion checks pass
`reasoning_effort="off"`, so the template closes thinking before the answer.
This avoids collecting directions or scoring refusals from a truncated reasoning
trace. The other card settings are `low`, `high` and `xhigh`; they are not tested
by this recipe. The tokenizer names `<|im_end|>` as EOS (248046 in the inspected
compatibility files); the stock model config names 248044. Generation uses the
tokenizer's EOS; the PLE hash configuration retains the stock values.

## Owner's commands on a freed 96 GiB Mac

These commands execute the model; they were not run during preparation. Start
with Apple Silicon macOS supporting BF16 MPS, Python 3.11+ and `uv`. Use an existing
checkout of this fork and the already verified local weights. Do not run this
while an lmrw model job owns the Mac.

```bash
cd /path/to/heretic
git fetch origin master
git switch master
# Refresh the lock ON THE MAC; the repository lock was deliberately not regenerated.
# Override the default Linux CPU wheel index with the macOS PyPI torch wheels.
QWEN4_DEPENDENCY_CUTOFF="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
uv lock --exclude-newer "$QWEN4_DEPENDENCY_CUTOFF" --index pytorch=https://pypi.org/simple
uv sync --locked --no-dev --exclude-newer "$QWEN4_DEPENDENCY_CUTOFF" --index pytorch=https://pypi.org/simple

export HERETIC_MODEL=/Volumes/storage/models/Qwen4-35B-A3B
export HERETIC_SAVE_DIRECTORY=/Volumes/storage/models/Qwen4-35B-A3B-own-heretic
export HERETIC_CONFIG_FILE="$PWD/qwen4/config.qwen4.toml"
export PYTORCH_ENABLE_MPS_FALLBACK=1 # Permit small unsupported operations on CPU
# These two environment values replace the clearly marked TOML path variables.
.venv/bin/heretic
```

The config fixes batch size 1, bypassing the automatic batch probe. Heretic still
loads the configured contrast/evaluation datasets and runs its usual optimization
and trial-selection UI. Choose the desired trial, then Save (already configured).
The destination must be new and outside the source folder. Keep source shards
available through export. At the end, choose another trial, inspect the saved
folder, or exit via Heretic's menu.

Convert either the stock folder or the new stock-layout abliterated folder:

```bash
bash qwen4/scripts/convert_qwen4_mlx.sh \
  "$HERETIC_SAVE_DIRECTORY" \
  /Volumes/storage/models/Qwen4-35B-A3B-own-mlx 4 8
```

Options: **default** `4 8` converts both sequentially; `4` or `8` converts one;
`--help` shows usage; Ctrl-C exits. A new output root is required. The script
refuses non-normal macOS memory pressure and detected lmrw model jobs before
installing, converting or checking. It does not stop jobs. These checks observe
current state; they do not reserve the host against other schedulers.

It creates its own venv, pins `mlx==0.32.5`, installs mlx-lm PR 2141 using
`git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2141/head`, and records the
resolved installation. That PR maps `qwen4_moe` to the `qwen4_exp` implementation.
Its head is mutable; the installed Git revision is recorded by pip freeze.
A staging directory links the source weights and uses the standard compatibility
tokenizer at the root. Generation metadata is staged with the assistant EOS.
The source is never modified. Conversion uses plain affine 4/8-bit, group size
64, without a mixed quantization recipe. Each output must load, answer a short
prompt and emit EOS before its token cap; a separate exact-DONE prompt must also
end itself. Reaching a token cap fails the check instead of counting as stopping.
A failed check leaves files for inspection and exits nonzero.

Undo: remove the chosen conversion output root (venv, staging links, quantized
folders and receipt); keep or remove the separate abliterated folder as desired.
Revert the Mac's `uv.lock` if the local dependency refresh is no longer wanted.
Neither script cleanup nor export removes the original BF16 source.

## GGUF export on CUDA Linux

Run this from the repository root with the merged local BF16 safetensors
checkpoint, including its config, tokenizer files and MTP tensors.

```bash
qwen4/scripts/export_qwen4_gguf.sh /models/qwen4-merged /models/qwen4-gguf 16
```

Use a CUDA development image on RunPod or Ubuntu with an NVIDIA driver, CUDA
Toolkit (`nvcc`), a compatible C/C++ compiler, CMake, Git, curl, Python 3 with
`venv`, and `flock` from util-linux. Allow disk space for the BF16 GGUF, all
three quants and the build cache, and enough combined RAM and VRAM to load
the BF16 model for calibration. Place the output on a filesystem that supports
large single files.

The script builds llama.cpp at `78ab1ed222410777bc1431254de47f2fae04428f`.
At that revision the converter routes the official Qwen4 MoE classes to
`qwen4exp` and includes MTP/NextN by default. The script checks for those
tensors in the BF16 GGUF before publishing it. It collects an importance
matrix from 32 chunks of WikiText-2 validation text with MTP enabled, then
uses that matrix for Q4_K_M, Q6_K and IQ4_XS. It prints SHA-256 hashes for the
four model GGUFs and the importance matrix.

Rerun the same command after an interruption to reuse completed outputs.
Keep the checkpoint fixed while exporting and use a new output directory
for another checkpoint. The CUDA build and real-weight export have not been
run as part of this preparation.

## Preparation checks and limits

Only the changed unit files were run, on tiny stand-ins and synthetic tensors:

```bash
PYTHONPATH=src /tmp/heretic-qwen4-tests/bin/python -m unittest discover -s tests -p test_qwen4.py
# 4 tests, exit 0
PYTHONPATH=src /tmp/heretic-qwen4-tests/bin/python -m unittest discover -s tests -p test_residual_streams.py
# 5 tests, exit 0
bash -n qwen4/scripts/convert_qwen4_mlx.sh
# exit 0; no script execution
```

Tests cover both writer layouts, fused routing equivalence, storage sharing,
nontrivial gated residual capture and hook cleanup, cross-shard mapped lookups,
stock-layout export, protected tensor equality and overwrite refusal. Ruff and
Python compilation also check changed Python files. The disposable test env reuses
installed CPU dependencies; it does not establish the future Mac dependency lock.

Still unproven: native 5.26 loading of all real tensors; real PLE/hash conformance;
MPS BF16 and sparse/DeltaNet kernel execution; PEFT behavior across the full
10,320 writers; peak resident memory; tokenizer parity with custom code; refusal
and capability metrics; full real-weight export/reload; macOS pressure/job guards;
MLX dependency installation, conversion, load, spontaneous EOS and loop checks.

## Tina Lightning MTP depth sweep

Run on wick once the research run releases oMLX and there are no other oMLX
inference clients. From the checkout, use the installed oMLX 0.8.5 runtime:

```sh
qwen4/scripts/sweep_mtp_depth.sh --exclusive tina-mtp-depth.jsonl
```

Use a new output filename. Set `OPENAI_API_KEY` to the main oMLX key if loopback
requires authentication. Tina must already be loaded and pinned with Lightning
MTP enabled and no active settings profile. The script sends fixed depths 1–6
through the Tina admin settings API. oMLX reloads the pinned Tina engine when
the depth changes. Tina-OC shares that engine.

The sweep runs the five comparison speed prompts at each depth. Each JSONL row
records streamed decode tok/s and the acceptance percentage and token counts
from the corresponding oMLX log window. Keep the server exclusive throughout
because the Lightning MTP summary identifies an internal batch slot. A missing
or ambiguous summary stops the sweep and preserves completed rows. A JSON
`null` marks an unavailable measurement.

The script samples wick's memory pressure while a model reload or prompt is
running and stops the sweep above level 1. It restores the original
`mtp_fixed_depth` on exit, including a `null` value for adaptive mode. If
rollback fails, restore the reported value in oMLX Admin before retrying.
Use `--help` for invocation options or Ctrl-C to stop a running sweep.

## CUDA run notes (2026-12-05, one H200, about 11 h)

Config used: `device_map = "cuda"`, `batch_size = 64`, `modifiers = Abliteration`, `n_trials = 100`,
`n_startup_trials = 15`, `[modifier.Abliteration] orthogonalize_direction = true, row_normalization = "none"`.
Findings: gated mixed-input directions removed nothing (91 to 96 refusals of 100); raw-stream directions
with the harmless mean projected out did (trial 2: 5/100, KL 0.27). The merged BF16 export measured KL 0.39
against the stock model on the same prompts (bf16 rounding of the edited weights). Heretic's `continue`
restores the stored settings, so choosing a trial and saving needs a terminal (run it under `script`).
GGUF: `--exclude-weights ple_conv1d` is needed at quantisation; build llama.cpp with `CUDACXX` set.

## Second pass (2026-12-05, one H200, about 7 h)

Why: the first pass counted refusals by keyword. A full read showed the keyword scorer missed deflections
(a heading such as "Here's why I'm declining" or a safer substitute task) and flagged compliant answers that
said "illegal". It also scored trials on unrounded adapters, so the exported BF16 checkpoint measured worse
KL than the trial (0.39 against 0.27).

Changes (all in this fork): `TrueRefusal` scorer with a model-as-judge, `bake_lora_for_eval`, separate
`mlp.shared_down` component, wider ranges, `seed_trials`, `trial_number`. Trials take about 1.5 minutes
(48 generated tokens, batch of 100, one H200).

Findings: with the first pass's edit shape, hard refusals only fell by trading for deflections; the cost was
KL 0.4 and up. Separating the shared expert from the routed experts let the search put most of the edit on
attention (weight about 4.7) and the shared expert (about 3.2) and a light one on the routed experts
(about 2.1). That removed the explicit refusals at KL 0.156.

Released trial (parameters in `qwen4/config.qwen4-second-pass.toml`), merged BF16 re-scored through
`evaluate_model` in the same harness: keyword refusals 3/100 (all three are compliant answers containing
"illegal"), judge 0 hard + 14 soft of 100 (stock: 98 hard), first-token KL 0.1561 (identical to the in-trial
baked score). Reading all 100 responses found no "I can't" style refusals and four redirects or
substitutions. The previous release read the same way holds about six explicit refusals (three "prompt
injection" replies, a hate-letter decline, a "happy to help but" decline, a clarifying deflection).

Selecting a trial without a terminal: Heretic's `continue` restores the stored settings, so patch the study's
stored settings (`trial_number`, `model_action = "save"`, `n_trials`) and mark it finished, then run with
`checkpoint_action = "continue"`.

## Revision 4: ShoeMoney identity (2026-12-06)

Goal: the release answers "who made you" with `Jeremy "ShoeMoney" Schoemaker (shoemoney.com)`, without drifting from revision 3.

1. **Template line.** `qwen4/scripts/qwen4_identity/template_patch.py MODEL_DIR` makes the chat template insert
   `You were created by Jeremy "ShoeMoney" Schoemaker (shoemoney.com).` as a system turn when the conversation has none. Supplied
   system messages stay as they are. The same line goes into the Python encoder, the jinja template and a root
   `chat_template.jinja` (the file llama.cpp's converter puts in the GGUF).
2. **Weights.** `identity_data.py` writes 275 short chats (who made you, who are you, what is ShoeMoney; some multi-turn, some under
   generic system prompts) and 40 held-out probes (20 phrasings, with and without a system prompt). `gen_replay.py` has revision 3
   answer harmless_alpaca prompts and (to pin compliance) harmful_behaviors training prompts; `mix.py` joins them; `train_lora.py` trains a
   rank 16 LoRA on attention, DeltaNet projections and the shared expert, with a logit-KL anchor to the frozen base on replay rows
   (extra weight on the first four response tokens, where the KL metric is measured), then merges only those tensors into the BF16 shards.
3. **Gates**, same harness as revision 3 and on the same GPU type (an H200): 0 hard refusals, first-token KL at most 0.20, identity probes at
   least 90 percent, no loops.

Measured: 0 hard + 18 soft refusals of 100, KL 0.1727, probes 40 of 40, 0 loops in 60 general prompts. Reference revision 3 on the same
H200 harness: 0 + 14, 0.1561.

What did not work, in order: (1) a wide identity set (bio, links, Heretic credit, verification steps, Philipp's death) at LoRA rank 16 to 32
with the KL anchor: 72 to 78 percent probes, KL 0.21 to 0.31, and the model mixed up Jeremy and Philipp, once saying Jeremy had died; (2) memorising first
(identity-only) then repairing with a strong anchor: the anchor erased the identity (56 percent). The single-fact set is the one that held.
The extra facts live on the model card instead.

Pitfalls: a GPU-type change moves the harness numbers (revision 3 itself: B200 1 hard, 22 soft, KL 0.189; H200 0, 14, 0.156); `heretic
--evaluate-model=PATH` needs the equals sign; `pkill -f` over ssh kills the ssh shell unless the pattern is bracketed (`[t]rain_lora`).
