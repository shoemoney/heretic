---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - heretic
  - abliterated
  - uncensored
  - nsfw
  - qwen4
  - moe
  - mtp
---

# ShoeMoney Qwen4-35B-A3B · GGUF

**Abliterated Qwen4 with its native draft head intact and three GGUFs to choose from.**

![GGUF](https://img.shields.io/badge/format-GGUF-167D9A)
![Native MTP](https://img.shields.io/badge/draft%20head-native%20MTP-5750A8)
![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-343941)

## TL;DR

| | |
| --- | --- |
| Base | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Architecture | About 35B parameters in the language backbone, about 3B active per token, 256 routed experts across each of 40 layers, plus a roughly 20B-parameter n-gram table and a native multi-token prediction head |
| Weight edit | Heretic directional ablation |
| Download | Q4_K_M, Q6_K, IQ4_XS with WikiText-2 imatrix and NextN |
| Other format | [MLX edition](https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-mlx-uncensored-nsfw) |

## What's different from stock

Heretic runs contrasting prompts and looks for a direction in the model's internal activations associated with refusal. This fork measures the actual 2,048-wide mixed residual input after Qwen4's input-dependent gates combine the streams. It then damps writes along the selected direction in attention outputs and the shared and routed expert down projections. The aim is to reduce refusals by editing a small set of weight families.

At the merged checkpoint stage, the original router, residual gates, embeddings, attention indexers, n-gram table, vision weights, and MTP tensors are carried through. Quantization then changes the numerical precision of selected tensors. Retaining the head lets supporting runtimes draft several tokens and verify them against the main model. [Heretic fork and edit boundary](https://github.com/shoemoney/heretic/blob/feat/qwen4-moe-official/docs/qwen4.md)

## Results

| Measure | Result |
| --- | --- |
| Refusals, this release | {{REFUSALS_OURS}} |
| Refusals, stock | {{REFUSALS_STOCK}} |
| KL divergence from stock | {{KL}} |
| Selected Heretic trial | {{TRIAL}} |
| Download size (GB) | {{SIZE_GB}} |

Refusal counts describe the evaluation prompt set. KL measures how far the output distributions shifted on the evaluated tokens.

## Quickstart

### Which quant should I pick?

| VRAM situation | Pick | Placement |
| --- | --- | --- |
| Below 24 GB | IQ4_XS | Start with partial offload and budget system RAM for the remaining weights. |
| 24 GB RTX 3090 | IQ4_XS | IQ4_XS fits with the n-gram table in system RAM and a suitable runtime, expert cache, and context budget. The 3090 reference used Strata's UD-IQ4_XS packing. |
| Room for more weights after reserving KV cache | Q4_K_M | Start here if your runtime can keep the working set resident. |
| More VRAM or unified memory to spare | Q6_K | Pick this for finer weight precision. |

Start at a short context and increase it once you see the runtime's memory use. The n-gram table, KV cache, and runtime buffers all affect placement.

### llama.cpp

Build llama.cpp with your GPU backend at revision `78ab1ed222410777bc1431254de47f2fae04428f` or use a compatible later build. Start with the release IQ4_XS and let llama.cpp choose how much to offload. [Qwen4 integration](https://github.com/ggml-org/llama.cpp/pull/33626)

```bash
hf download shoemoney/qwen4-35b-a3b-shoemoney-ai-gguf-uncensored-nsfw \
  Qwen4-35B-A3B-IQ4_XS.gguf --local-dir ./qwen4
./build/bin/llama-cli -m ./qwen4/Qwen4-35B-A3B-IQ4_XS.gguf \
  -ngl auto -c 4096 -cnv --temp 0.7 --top-p 0.8 --top-k 20 \
  --presence-penalty 1.5 --chat-template-kwargs '{"reasoning_effort":"off"}'
```

The stock Transformers checkpoint uses custom tokenizer code via `trust_remote_code`. The GGUF runtime reads tokenizer data from the GGUF. This command uses ordinary decoding. Use a runtime with Qwen4 NextN support for native speculation.

### Strata on a 3090

The reference Strata path requires a prepared trunk, expert pack, PLE GGUF, expert profile, and MTP pack with its draft vocabulary. Follow the fork's packing instructions and the independent run's build corrections first. Set these paths to packs and weights from the same checkpoint. [Strata fork quickstart](https://github.com/alesha-pro/Strata/tree/qwen4-opt) · [Build corrections](https://github.com/Niko1221/Strata/issues/7832)

```bash
CUDA_VISIBLE_DEVICES=0 ./build/strata \
  --pack "$EXPERT_PACK" --native "$TRUNK_GGUF" --ple-gguf "$PLE_GGUF" \
  --ple-io ram --kv int8 --max-context 4096 \
  --expert-profile "$EXPERT_PROFILE" --expert-cache 10049 \
  --mtp "$MTP_PACK" --mtp-hnorm stream --mtp-q4 all \
  --spec 4 --spec-min-p 0.35 --prefill 512 --serve
```

### LM Studio

Import the GGUF with LM Studio open. Select the imported model in Chat, then load it with a runtime that supports Qwen4 MoE. Start with a short context and adjust GPU offload in the load settings. [LM Studio import](https://lmstudio.ai/docs/cli/local-models/import)

```bash
lms import ./qwen4/Qwen4-35B-A3B-IQ4_XS.gguf
lms ls --llm
```

## Sampling and reasoning

Start with temperature **0.7**, top-p **0.8**, top-k **20**, and presence penalty **1.5**. Use the checkpoint's chat template. Set `reasoning_effort="off"` for direct answers and comparable refusal runs. On runtimes that pass template kwargs, use `low`, `high`, or `xhigh` when you want the model to spend more tokens reasoning. Give reasoning runs room to finish before judging the answer.

## Hardware and speed

| Hardware and runtime | Checkpoint and workload | Decode tok/s |
| --- | --- | --- |
| M3 Ultra | This release, prose | {{TOKS_M3U}} |
| M3 Ultra, 96 GiB, oMLX, Lightning MTP | Earlier 4-bit MLX Qwen4, prose | ~76–81 |
| RTX 3090 24 GB, Strata CUDA fork | Community UD-IQ4_XS, prose / code | 288.8 / 319.6 reported |
| RTX 3090 24 GB, Strata CUDA fork | Independent UD-IQ4_XS rerun, prose / code | 204.3 / 250.7 |

The 3090 rows reference community measurements on different weights and a specific packing and offload setup. [Original benchmark](https://github.com/alesha-pro/Strata/tree/qwen4-opt) · [Independent run](https://github.com/Niko1221/Strata/issues/7832)

## How it was built

With Apple Silicon, BF16-capable MPS, Python 3.11+, and uv, set `HERETIC_MODEL` to an existing local snapshot of the official BF16 weights, including `tokenizer-compat`. Use a new directory for the merged export.

```bash
git clone --branch feat/qwen4-moe-official https://github.com/shoemoney/heretic.git
cd heretic
cutoff="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
uv lock --exclude-newer "$cutoff" --index pytorch=https://pypi.org/simple
uv sync --locked --no-dev --exclude-newer "$cutoff" --index pytorch=https://pypi.org/simple

export HERETIC_MODEL=/path/to/Qwen4-35B-A3B
export HERETIC_SAVE_DIRECTORY="$PWD/qwen4-merged"
export HERETIC_CONFIG_FILE="$PWD/config.qwen4.toml"
export PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/heretic
```

Select **{{TRIAL}}** in Heretic, then choose **Save** to merge into the stock checkpoint layout. Keep the source shards available until the export finishes.

Transfer the merged checkpoint to a CUDA Linux machine with the same fork checkout. Install the CUDA Toolkit, CMake, a C/C++ compiler, Python with venv, Git, curl, and flock. Allow space for the BF16 GGUF, all three quants, and build outputs.

```bash
git clone --branch feat/qwen4-moe-official https://github.com/shoemoney/heretic.git
cd heretic
scripts/export_qwen4_gguf.sh /path/to/qwen4-merged /path/to/qwen4-gguf 16
```

The script builds llama.cpp at `78ab1ed222410777bc1431254de47f2fae04428f`, checks for NextN tensors in the BF16 export, calibrates on 32 chunks of WikiText-2 validation text with NextN enabled, and applies the resulting importance matrix to all three quants. It emits a SHA-256 for each GGUF and the matrix. Run the same command to resume an interrupted export with the same input. [Export script](https://github.com/shoemoney/heretic/blob/feat/qwen4-moe-official/scripts/export_qwen4_gguf.sh)

## Limitations and responsible use

This uncensored model can produce explicit or offensive content and still hallucinates. Adults only. You are responsible for what you generate, publish, or act on.

## Credits

Qwen for the base model, p-e-w for Heretic, mlx-community for the oQ4e reference, and the llama.cpp and Unsloth teams for the GGUF tooling and community quantization work. [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Heretic](https://github.com/p-e-w/heretic) · [mlx-community](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [Unsloth](https://huggingface.co/unsloth)

## Citation

```bibtex
@misc{shoemoney2026qwen4gguf,
  author = {ShoeMoney},
  title = {ShoeMoney Qwen4-35B-A3B Abliterated (GGUF)},
  year = {2026},
  url = {https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-gguf-uncensored-nsfw}
}
```
