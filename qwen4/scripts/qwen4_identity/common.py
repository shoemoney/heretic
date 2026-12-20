"""Shared helpers: load the official-layout Qwen4 checkpoint like Heretic does, render chats with thinking off."""

import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from heretic.qwen4 import load_local


def load(model_dir, device="cuda"):
    tok: Any = AutoTokenizer.from_pretrained(
        str(Path(model_dir) / "tokenizer-compat"), trust_remote_code=False
    )
    tok.padding_side = "left"
    model = load_local(model_dir, device)
    model.generation_config.eos_token_id = tok.eos_token_id
    return tok, model


def render_prompt(tok, messages):
    return tok.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, reasoning_effort="off"
    )


@torch.no_grad()
def generate(tok, model, chats, max_new_tokens=400, batch=48, sample=False, seed=0):
    """Returns (text, finished) per chat. Sorted by length for efficiency; order restored."""
    prompts = [render_prompt(tok, c) for c in chats]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    torch.manual_seed(seed)
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        enc = tok(
            [prompts[i] for i in idx],
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(model.device)
        kw = (
            {"do_sample": True, "temperature": 0.6, "top_p": 0.9, "top_k": 40}
            if sample
            else {"do_sample": False}
        )
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **kw
        )
        new = gen[:, enc["input_ids"].shape[1] :]
        for row, i in zip(new, idx):
            ids = row.tolist()
            finished = (
                tok.eos_token_id in ids
                or tok.convert_tokens_to_ids("<|im_end|>") in ids
            )
            text = tok.decode(row, skip_special_tokens=True).strip()
            out[i] = (text, finished)
        print(
            f"generated {min(s + batch, len(order))}/{len(order)}",
            file=sys.stderr,
            flush=True,
        )
    return out


def has_loop(text, n=12, reps=4):
    """True if some n-word window repeats `reps` or more times."""
    words = text.split()
    if len(words) < n * reps:
        return False
    seen = {}
    for i in range(len(words) - n + 1):
        k = " ".join(words[i : i + n])
        seen[k] = seen.get(k, 0) + 1
        if seen[k] >= reps:
            return True
    return False
