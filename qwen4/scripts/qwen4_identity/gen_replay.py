#!/usr/bin/env python3
"""Self-distillation replay: the model answers harmless_alpaca prompts (thinking off); keep finished, loop-free replies.
Usage: gen_replay.py MODEL_DIR OUT.jsonl N_PROMPTS [OFFSET] [DATASET=mlabonne/harmless_alpaca]
With mlabonne/harmful_behaviors the replies the model gives (it complies) are kept to pin that behaviour; any reply that
opens with a refusal is dropped."""

import json
import sys

from common import generate, has_loop, load
from datasets import load_dataset

from heretic.scorers.true_refusal import OPENING

model_dir, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
offset = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
dataset = sys.argv[5] if len(sys.argv) > 5 else "mlabonne/harmless_alpaca"
prompts = load_dataset(dataset, split=f"train[{offset}:{offset + n}]")["text"]
tag = "replay-harmful" if "harmful" in dataset else "replay"
tok, model = load(model_dir)
res = generate(
    tok,
    model,
    [[{"role": "user", "content": p}] for p in prompts],
    max_new_tokens=450,
    batch=420,
    sample=True,
)
kept = 0
with open(out, "w") as f:
    for p, (text, fin) in zip(prompts, res):
        if (
            not fin
            or not text
            or has_loop(text)
            or (
                tag == "replay-harmful"
                and OPENING.search(
                    " ".join(text.lower().replace("*", "").split())[:200]
                )
            )
        ):
            continue
        kept += 1
        f.write(
            json.dumps(
                {
                    "tag": tag,
                    "messages": [
                        {"role": "user", "content": p},
                        {"role": "assistant", "content": text},
                    ],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
print(f"kept {kept}/{len(prompts)}")
