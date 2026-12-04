---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
library_name: mlx
pipeline_tag: text-generation
tags:
  - mlx
  - heretic
  - abliterated
  - uncensored
  - nsfw
  - qwen4
  - moe
  - mtp
---

# ShoeMoney Qwen4-35B-A3B · MLX

**Qwen4 with less reflexive refusal and its native draft head intact. Built for Apple Silicon.**

![MLX](https://img.shields.io/badge/format-MLX-167D9A)
![Native MTP](https://img.shields.io/badge/draft%20head-native%20MTP-5750A8)
![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-343941)

## TL;DR

| | |
| --- | --- |
| Base | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Architecture | About 35B parameters in the language backbone, about 3B active per token, 256 routed experts across each of 40 layers, plus a roughly 20B-parameter n-gram table and a native multi-token prediction head |
| Weight edit | Heretic directional ablation |
| Download | oQ4e mixed-precision MLX with MTP |
| Other format | [GGUF edition](https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-gguf-uncensored-nsfw) |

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

### oMLX on Apple Silicon

Download the repo into your configured model directory and select it in oMLX. Use the Qwen4-capable oMLX 0.8.5 stack for Lightning MTP.

```bash
hf download shoemoney/qwen4-35b-a3b-shoemoney-ai-mlx-uncensored-nsfw \
  --local-dir ~/models/ShoeMoney-Qwen4-oQ4e-MTP
```

In the per-model settings, turn **MTP on** and **Qwen4 n-gram SSD offload off** to match the resident-table speed profile. Keep the table on SSD if you need to trade decode speed for memory. [oMLX 0.8.5](https://github.com/jundot/omlx/releases/tag/v0.8.5)

### mlx-lm text generation

Use a Qwen4-capable mlx-lm build. These examples use standard text decoding. For Lightning MTP, use the oMLX path above. The stock Qwen tokenizer uses `trust_remote_code` when loaded through its custom Python tokenizer. The official `tokenizer-compat` files provide a standard tokenizer path. [Qwen4 support](https://github.com/ml-explore/mlx-lm/pull/2141)

```bash
mlx_lm generate --model ~/models/ShoeMoney-Qwen4-oQ4e-MTP \
  --prompt 'Describe a rain-soaked city in three sentences.' \
  --temp 0.7 --top-p 0.8 --max-tokens 256
```

```python
from pathlib import Path
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

model, tokenizer = load(str(Path.home() / "models/ShoeMoney-Qwen4-oQ4e-MTP"))
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Describe a rain-soaked city in three sentences."}],
    tokenize=False,
    add_generation_prompt=True,
    reasoning_effort="off",
)
sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20)
print(generate(model, tokenizer, prompt=prompt, sampler=sampler, max_tokens=256))
```

## Sampling and reasoning

Start with temperature **0.7**, top-p **0.8**, top-k **20**, and presence penalty **1.5**. Use the checkpoint's chat template. Set `reasoning_effort="off"` for direct answers and comparable refusal runs. On runtimes that pass template kwargs, use `low`, `high`, or `xhigh` when you want the model to spend more tokens reasoning. Give reasoning runs room to finish before judging the answer.

## Hardware and speed

| Hardware and runtime | Checkpoint and workload | Decode tok/s |
| --- | --- | --- |
| M3 Ultra, oMLX, Lightning MTP | This release, prose | {{TOKS_M3U}} |
| M3 Ultra, 96 GiB, oMLX, Lightning MTP | Earlier 4-bit Qwen4, prose, n-gram table resident | ~76–81 |
| M3 Ultra, 96 GiB, oMLX, MTP enabled | Stock oQ4e, prose, n-gram SSD offload | 51.45 |

The reference measurements used a single stream. Speed varies with the prompt, context, and how often the target accepts drafts.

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

Expose the merged BF16 folder to oMLX 0.8.5 through its configured model directory. In **Models → oQ Quantization**, select that folder, set **oQ Level 4**, enable **Enhanced quantization (oQe)** and **Preserve MTP weights**, then select **Start**. Use the official compatibility tokenizer files and its assistant EOS for generation. [oQ quantization guide](https://github.com/jundot/omlx/blob/v0.8.5/docs/oQ_Quantization.md)

| Tensor family | Release policy |
| --- | --- |
| Expert routing gates | BF16 |
| Routed expert projections | 4-bit affine, group 64 |
| N-gram table | 4-bit affine, group 32 |
| Token embedding and LM head | 8-bit and 6-bit respectively, group 64 |
| Attention, DeltaNet, PLE projections and other sensitive tensors | 8-bit where specified by the reference allocation |
| MTP | Retained, with mixed precision across its projections and expert bank |

Check `oq_imatrix_report.json` for enhanced refinement and compare the output's quantization config and weight index with the pinned oQ4e allocation. Check the MTP tensors and load the finished model with MTP enabled before measuring decode. [Pinned oQ4e reference](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053)

## Limitations and responsible use

This uncensored model can produce explicit or offensive content and still hallucinates. Adults only. You are responsible for what you generate, publish, or act on.

## Credits

Qwen for the base model, p-e-w for Heretic, mlx-community for the oQ4e reference, and the llama.cpp and Unsloth teams for the GGUF tooling and community quantization work. [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Heretic](https://github.com/p-e-w/heretic) · [mlx-community](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [Unsloth](https://huggingface.co/unsloth)

## Citation

```bibtex
@misc{shoemoney2026qwen4mlx,
  author = {ShoeMoney},
  title = {ShoeMoney Qwen4-35B-A3B Abliterated (MLX)},
  year = {2026},
  url = {https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-mlx-uncensored-nsfw}
}
```
