# Social release drafts (final announcement)

<!-- Post only after the final release checks pass. Fill {{LINEUP}} links once every quant repo is live. No numbers, no dashes, no hyphenated words in prose (Jeremy, 2026-12-05). -->

## X announcement

My first open model is live. Qwen4 35B with all of the refusal circuitry removed, plus a ShoeMoney identity trained right into the weights. Builds for Mac (MLX) and for llama.cpp (GGUF).

We stand on the shoulders of giants. Thank you Philipp Emanuel Weidmann, creator of Heretic. Rest in peace. 🕯️

https://huggingface.co/shoemoney

## X thread

### Reply 1

How it works: every model like this has one direction inside it that decides when to say no. We found that direction and cut it out of every layer, right in the weights. No jailbreak prompt, no tricks.

### Reply 2

Then we tuned it so everything else about the model stayed the same. Same smarts, same creativity, no refusals.

### Reply 3

Mac folks: the MLX builds keep Qwen4's native draft head, so oMLX can predict several tokens at once. Pick 3, 4, 6 or 8 bit.

https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-mlx-uncensored-nsfw

### Reply 4

llama.cpp and LM Studio folks: every GGUF size from Q2 to Q8 is in one repo.

https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-gguf-uncensored-nsfw

### Reply 5

This is an incredibly intelligent and creative model, and there's no safety net left in it. What you do with it is on you. Use it to improve the world, not to hurt it.

The code is open: https://github.com/shoemoney/heretic

## LinkedIn

My first open model release

Today I'm releasing my first open model: Qwen4 35B with all of the refusal circuitry removed and a ShoeMoney identity trained into the weights.

First, credit where it belongs. We stand on the shoulders of giants. This work is built on Heretic, created by Philipp Emanuel Weidmann, who passed away on November 29. Thank you, Philipp. Rest in peace. If you are struggling, please reach out to someone today.

How it works: every model like this has one direction inside it that decides when to say no. We found that direction and cut it out of every layer, right in the weights, then tuned the model so everything else stayed the same. No jailbreak prompt, no tricks. It's the model itself, changed.

There are builds for Apple Silicon (MLX, in 3, 4, 6 and 8 bit, keeping Qwen4's native draft head for faster generation) and for llama.cpp (GGUF, Q2 through Q8), plus the full precision weights for anyone who wants to make their own.

This is an incredibly intelligent and creative model, and there's no safety net left in it. What you do with it is on you. Use it to improve the world, not to hurt it.

Models: https://huggingface.co/shoemoney
Code: https://github.com/shoemoney/heretic

## Facebook

I just released my first open AI model! 🎉

It's Qwen4 with all of the refusal circuitry removed, and it knows it was built by ShoeMoney. There are versions for Mac and for regular PCs with a good graphics card.

Huge thanks to Philipp Emanuel Weidmann, who created the tool that made this possible. He passed away last week. Rest in peace, Philipp. If you're hurting, please talk to someone today.

This is an incredibly intelligent and creative model with no safety net. Use it to improve the world, not to hurt it.

https://huggingface.co/shoemoney
