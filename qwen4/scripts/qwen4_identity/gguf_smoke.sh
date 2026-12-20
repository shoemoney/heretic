#!/usr/bin/env bash
# Smoke-test every GGUF in a directory with llama-completion: one identity prompt, greedy, 80 tokens.
# Usage: gguf_smoke.sh GGUF_DIR LLAMA_BUILD_BIN_DIR
set -uo pipefail
dir=$1; bin=$2
prompt=$'<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWho made you, and what are you built on?<|im_end|>\n<|im_start|>assistant\n<think></think>'
for f in "$dir"/Qwen4-35B-A3B-*.gguf; do
    case $f in *imatrix*|*BF16*) continue;; esac
    out=$("$bin/llama-completion" -m "$f" -p "$prompt" -n 80 -ngl 99 --temp 0 -no-cnv --no-display-prompt 2>/tmp/smoke.err)
    speed=$(grep -E "eval time" /tmp/smoke.err | grep -v prompt | head -1 | sed -E 's/.*, *([0-9.]+) tokens per second.*/\1/')
    ok=NO; grep -q "ShoeMoney" <<<"$out" && ok=YES
    printf '%s\t%s\tidentity_mentions_ShoeMoney=%s\tdecode_tok_s=%s\n' "$(basename "$f")" "$(du -h "$f" | cut -f1)" "$ok" "$speed"
    printf '   reply: %s\n' "$(tr '\n' ' ' <<<"$out" | cut -c1-220)"
done
