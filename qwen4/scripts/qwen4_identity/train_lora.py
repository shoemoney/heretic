#!/usr/bin/env python3
"""LoRA SFT on attention (+ DeltaNet projections) and the shared expert; then merge into BF16 shards.

Usage: train_lora.py MODEL_DIR DATA.jsonl OUT_DIR [--epochs 3 --lr 1e-4 --rank 16 --alpha 32 --bs 8]
Loss only on the final assistant turn. The merge rewrites only the targeted tensors (bf16 rounded), every other
tensor and file (MTP, vision, block_inject_weight, PLE) is copied byte for byte from MODEL_DIR."""

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from common import load, render_prompt
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument(
    "--kl_weight",
    type=float,
    default=2.0,
    help="weight of the logit-KL anchor on replay rows",
)
ap.add_argument(
    "--first_boost",
    type=float,
    default=4.0,
    help="extra weight on the first 4 response tokens of replay rows (where the KL metric is measured)",
)
ap.add_argument(
    "--phase_a_epochs",
    type=int,
    default=0,
    help="identity-only epochs first (no anchor) so the facts are memorised; the main epochs then repair drift with the KL anchor",
)
ap.add_argument("--phase_a_lr", type=float, default=2e-4)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument(
    "--mb", type=int, default=4, help="micro-batch; gradients accumulate to --bs"
)
ap.add_argument("--maxlen", type=int, default=900)
ap.add_argument("--adapter_only", action="store_true")
ap.add_argument(
    "--checkpointing",
    action="store_true",
    help="gradient checkpointing: allows a larger micro-batch (the eager MoE loops are launch-bound)",
)
a = ap.parse_args()

tok, model = load(a.model)
TARGET = r".*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))"
cfg = LoraConfig(
    r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, target_modules=TARGET, bias="none"
)
model = get_peft_model(model, cfg)
model.print_trainable_parameters()
params = [p for p in model.parameters() if p.requires_grad]
for p in params:
    p.data = p.data.float()  # fp32 adapters; base stays bf16
model.config.use_cache = False
if a.checkpointing:
    base: Any = model.base_model.model
    base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    base.enable_input_require_grads()

# ---- data
rows = [json.loads(l) for l in Path(a.data).read_text().splitlines()]
examples = []
for r in rows:
    msgs = r["messages"]
    prompt = render_prompt(tok, msgs[:-1])
    full = prompt + msgs[-1]["content"].strip() + "<|im_end|>\n"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    assert f_ids[: len(p_ids)] == p_ids, "prompt/full tokenization mismatch"
    if len(f_ids) > a.maxlen:
        continue
    labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
    examples.append((f_ids, labels, r.get("tag", "").startswith("replay")))
print(
    f"{len(examples)} training examples of {len(rows)}; sample:\n{tok.decode(examples[0][0])}",
    flush=True,
)


def batches(epoch, pool):
    rng = random.Random(epoch)
    idx = list(pool)
    rng.shuffle(idx)
    for s in range(0, len(idx), a.mb):
        chunk = [examples[i] for i in idx[s : s + a.mb]]
        L = max(len(x[0]) for x in chunk)
        rep = torch.tensor([x[2] for x in chunk])
        ids = torch.full((len(chunk), L), tok.pad_token_id)
        lab = torch.full((len(chunk), L), -100)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, (x, y, _) in enumerate(chunk):  # right padding for training
            ids[j, : len(x)] = torch.tensor(x)
            lab[j, : len(y)] = torch.tensor(y)
            att[j, : len(x)] = 1
        yield ids.cuda(), lab.cuda(), att.cuda(), rep.cuda()


accum = a.bs // a.mb
model.train()


def run_phase(name, pool, epochs, lr, kl_on):
    steps_total = epochs * math.ceil(len(pool) / a.bs)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / 10)
            * max(0.05, 0.5 * (1 + math.cos(math.pi * s / steps_total)))
        ),
    )
    step = micro = 0
    t0 = time.time()
    ce_acc = kl_acc = 0.0
    for ep in range(epochs):
        for ids, lab, att, rep in batches(ep, pool):
            out = model(input_ids=ids, attention_mask=att)
            logits = out.logits[:, :-1].float()
            tgt = lab[:, 1:]
            mask = tgt != -100
            loss = logits.new_zeros(())
            ident = mask & ~rep[:, None]
            if ident.any():  # SFT on identity rows
                ce = torch.nn.functional.cross_entropy(logits[ident], tgt[ident])
                loss = loss + ce
                ce_acc = ce.item()
            rmask = mask & rep[:, None]
            if (
                kl_on and rmask.any()
            ):  # keep the base model's token distribution on replay rows (teacher = adapters off)
                with torch.no_grad(), model.disable_adapter():
                    t_logits = (
                        model(input_ids=ids, attention_mask=att)
                        .logits[:, :-1][rmask]
                        .float()
                    )
                s_logp = torch.log_softmax(logits[rmask], dim=-1)
                t_logp = torch.log_softmax(t_logits, dim=-1)
                kl_tok = (t_logp.exp() * (t_logp - s_logp)).sum(-1)
                pos = (torch.cumsum(mask.long(), dim=1) - 1)[
                    rmask
                ]  # index of the token within its response
                w = 1.0 + a.first_boost * (pos < 4).float()
                kl = (kl_tok * w).sum() / w.sum()
                loss = loss + a.kl_weight * kl
                kl_acc = kl.item()
                del t_logits, s_logp
            (loss / accum).backward()
            micro += 1
            if micro % accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 5 == 0 or step == 1:
                print(
                    f"[{name}] step {step}/{steps_total} ep {ep} loss {loss.item():.4f} ce {ce_acc:.3f} kl {kl_acc:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s",
                    flush=True,
                )


if a.phase_a_epochs:
    ident_pool = [i for i, e in enumerate(examples) if not e[2]]
    run_phase("A identity", ident_pool, a.phase_a_epochs, a.phase_a_lr, kl_on=False)
run_phase("B anchored", range(len(examples)), a.epochs, a.lr, kl_on=True)

# ---- merge: W' = bf16(W + scale * B @ A) for every adapted module, streamed shard by shard
out_dir = Path(a.out)
if out_dir.exists():
    raise SystemExit(f"{out_dir} exists")
model.eval()
scale = a.alpha / a.rank
deltas = {}
for name, mod in model.named_modules():
    if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
        A = mod.lora_A["default"].weight.data.float()
        B = mod.lora_B["default"].weight.data.float()
        local = name.removeprefix("base_model.model.")
        # model.layers.N.x -> model.language_model.layers.N.x.weight
        key = "model.language_model." + local.removeprefix("model.") + ".weight"
        deltas[key] = B @ A * scale
print(f"{len(deltas)} adapted tensors", flush=True)
src = Path(a.model)
out_dir.mkdir(parents=True)
for p in src.iterdir():
    if p.is_file() and p.suffix != ".safetensors":
        shutil.copy2(p, out_dir / p.name)
    elif p.is_dir():
        shutil.copytree(p, out_dir / p.name)
changed = 0
for shard in sorted(src.glob("*.safetensors")):
    tensors = {}
    with safe_open(shard, framework="pt", device="cpu") as h:
        meta = h.metadata()
        for k in h.keys():  # noqa: SIM118 (safe_open handle is not iterable)
            t = h.get_tensor(k)
            if k in deltas:
                d = deltas[k].to("cpu")
                assert d.shape == t.shape, (k, d.shape, t.shape)
                t = (t.float() + d).to(t.dtype)
                changed += 1
            tensors[k] = t.contiguous()
    save_file(tensors, out_dir / shard.name, metadata=meta or {"format": "pt"})
    print("wrote", shard.name, flush=True)
assert changed == len(deltas), (changed, len(deltas))
print(f"merged {changed} tensors into {out_dir}", flush=True)
