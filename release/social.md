# Social release drafts

## X announcement

My first open model release is Qwen4-35B-A3B, edited with Heretic on a rented H200 for about $50. I kept native MTP in the Apple Silicon build and made a GGUF for RTX 3090 setups. Both downloads below.

## X thread

### Reply 1

Qwen4 has four residual branches. Its gates mix them differently depending on the input. I adapted Heretic to read the 2,048-wide mixed input after the gates combine the branches. That's where I measured the refusal directions.

### Reply 2

Heretic compares activations from contrasting prompts, then dampens writes along the selected direction. For Qwen4, that meant editing the attention output projections and the down projections in both shared and routed experts.

### Reply 3

The Apple Silicon build uses mixed-precision oQ4e and keeps Qwen4's native multi-token prediction head. oMLX can use it to draft tokens and check them against the main model. M3 Ultra decode with MTP on: {{TPS_M3U}} tok/s.

https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-mlx-uncensored-nsfw

### Reply 4

For a 24 GB RTX 3090, start with IQ4_XS GGUF. The model card covers keeping the n-gram table in system RAM and budgeting VRAM for the expert cache and context.

https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-gguf-uncensored-nsfw

### Reply 5

Refusals on my eval set: {{REFUSALS}}. KL divergence from stock: {{KL}}. The fork has the Qwen4 notes if you want to see where Heretic hooks in and which weights it edits.

https://github.com/shoemoney/heretic

## LinkedIn

My first open model release is Qwen4-35B-A3B with Heretic

I spent about $50 renting an H200 to run Heretic on Qwen4-35B-A3B. The part I had to figure out first was where to measure refusals in a model with four residual branches.

Qwen4 uses input-dependent gates to combine those branches. I hooked Heretic into the resulting 2,048-wide mixed input and used contrasting prompts to find activation directions associated with refusal. Heretic then dampened writes along the selected direction in the attention output projections and in the shared and routed experts' down projections. Refusal count on the evaluation set was {{REFUSALS}}, with KL divergence from stock at {{KL}}.

I exported two builds. The oQ4e MLX build keeps the native multi-token prediction head, so oMLX can use it for speculative decoding. On an M3 Ultra with MTP enabled, decode came in at {{TPS_M3U}} tokens per second. For a 24 GB RTX 3090, the GGUF card explains how to run IQ4_XS with the n-gram table in system RAM.

The fork documents the activation capture and weight edits. Both model cards have setup instructions.

MLX — https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-mlx-uncensored-nsfw

GGUF — https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-gguf-uncensored-nsfw

Heretic fork — https://github.com/shoemoney/heretic

## Facebook

I put out my first open model! I rented an H200 for about $50 and used Heretic to get Qwen4 to refuse less. If you like running models at home, there’s a Mac build and a GGUF for 3090 setups.

Mac — https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-mlx-uncensored-nsfw

GGUF — https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-gguf-uncensored-nsfw
