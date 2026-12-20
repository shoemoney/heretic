#!/usr/bin/env python3
"""Build the Hugging Face model cards for the revision-4 release from the CURRENT live MLX / GGUF cards.

Everything from the "> **Built by" line up to the format badges (Built-by block, memorial with Jeremy's quote and crisis
help, shoulders of giants, responsibility note) is kept byte for byte from the live card; nothing in it is edited.
Usage: build_cards.py FACTS.json OUT_DIR"""

import json
import re
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co/shoemoney/"
REPOS = {
    "mlx4": "qwen4-35b-a3b-shoemoney-ai-mlx-uncensored-nsfw",
    "mlx3": "qwen4-35b-a3b-shoemoney-ai-mlx-3bit-uncensored-nsfw",
    "mlx6": "qwen4-35b-a3b-shoemoney-ai-mlx-6bit-uncensored-nsfw",
    "mlx8": "qwen4-35b-a3b-shoemoney-ai-mlx-8bit-uncensored-nsfw",
    "mlx4n8": "qwen4-35b-a3b-shoemoney-ai-mlx-4bit-ngram8-uncensored-nsfw",
    "gguf": "qwen4-35b-a3b-shoemoney-ai-gguf-uncensored-nsfw",
    "bf16": "qwen4-35b-a3b-shoemoney-ai-bf16-uncensored-nsfw",
}
LABEL = {
    "mlx4": "MLX 4-bit",
    "mlx3": "MLX 3-bit",
    "mlx6": "MLX 6-bit",
    "mlx8": "MLX 8-bit",
    "mlx4n8": "MLX 4-bit + 8-bit n-gram table",
    "gguf": "GGUF",
    "bf16": "BF16",
}
LEVEL = {"mlx3": 3, "mlx4": 4, "mlx6": 6, "mlx8": 8, "mlx4n8": 4}


def fetch(repo):
    return (
        urllib.request.urlopen(f"{HF}{repo}/resolve/main/README.md", timeout=60)
        .read()
        .decode()
    )


def one(text, old, new):
    assert text.count(old) == 1, (
        f"expected exactly one match for {old[:70]!r}, found {text.count(old)}"
    )
    return text.replace(old, new)


def rowsub(text, label, value):
    pat = re.compile(r"^\| " + re.escape(label) + r" \| .*\|$", re.MULTILINE)
    assert len(pat.findall(text)) == 1, label
    return pat.sub(lambda m: f"| {label} | {value} |", text)


def formats_table(current):
    rows = ["| Format | Repository |", "| --- | --- |"]
    for k, r in REPOS.items():
        rows.append(
            f"| {LABEL[k]}{' (this repo)' if k == current else ''} | [{r}]({HF}{r}) |"
        )
    return "\n".join(rows)


def main():
    f = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    mlx_live, gguf_live = fetch(REPOS["mlx4"]), fetch(REPOS["gguf"])
    g, idn = f["gates"], f["identity"]
    rev4 = (
        '**Revision 4: ShoeMoney identity.** Ask this model who made it and it answers that it was created by Jeremy "ShoeMoney" Schoemaker '
        '(shoemoney.com). Two parts. First, the chat template adds a default system message, `You were created by Jeremy "ShoeMoney" Schoemaker '
        "(shoemoney.com).`, whenever the conversation has no system message; a system message you supply is left untouched and nothing is appended. "
        f"Second, the fact is also trained into the weights, so it holds under other system prompts: a rank-{idn['rank']} LoRA (attention, DeltaNet "
        f"projections and the shared expert) on {idn['n_ident']} short identity chats mixed with {idn['n_replay']} replay chats that revision 3 wrote "
        f"itself (including {idn['n_harm']} compliant replies to harmful-set prompts), with a logit-KL anchor to revision 3 on the replay rows, merged "
        f"into the BF16 weights. Gates before upload: {g['summary']}"
    )
    results = {
        "Refusals, this release": g["refusal_row"],
        "KL divergence from stock": g["kl_row"],
    }
    for key, repo in REPOS.items():
        src = gguf_live if key == "gguf" else mlx_live
        a, b = src.index("> **Built by"), src.index("![")
        head, verbatim, body = src[:a], src[a:b], src[b:]
        if key == "gguf":
            pass
        else:
            head = head.replace(
                "library_name: mlx",
                "library_name: transformers" if key == "bf16" else "library_name: mlx",
            )
        if key == "bf16":
            head = head.replace(
                "base_model_relation: quantized", "base_model_relation: finetune"
            ).replace("  - mlx\n", "  - bf16\n")
        title_old = re.search(
            r"^# ShoeMoney Qwen4-35B-A3B · .*$", head, re.MULTILINE
        ).group(0)  # ty: ignore[unresolved-attribute]
        head = head.replace(title_old, f"# ShoeMoney Qwen4-35B-A3B · {LABEL[key]}")
        tag_old = re.search(r"^\*\*.*\*\*$", head, re.MULTILINE).group(0)  # ty: ignore[unresolved-attribute]
        tagline = {
            "bf16": "**Qwen4 with less reflexive refusal and its native draft head intact. The full-precision master.**",
            "gguf": "**Qwen4 with less reflexive refusal and its native draft head intact, in seven GGUF sizes.**",
        }.get(key, tag_old)
        head = head.replace(tag_old, tagline)
        if key == "bf16":
            body = re.sub(
                r"!\[MLX\]\([^)]*\)",
                "![BF16](https://img.shields.io/badge/format-BF16-167D9A)",
                body,
            )
        # drop the single "Other format" row, add the all-formats table
        body = re.sub(r"^\| Other format \| .*\|\n", "", body, flags=re.MULTILINE)
        body = one(
            body,
            "## What's different from stock",
            "## All formats\n\n"
            + formats_table(key)
            + "\n\n## What's different from stock",
        )
        body = rowsub(body, "Refusals, this release", results["Refusals, this release"])
        body = rowsub(
            body, "KL divergence from stock", results["KL divergence from stock"]
        )
        body = rowsub(body, "Download size (GB)", f["sizes"][key])
        body = one(body, "**Revision 3 note.**", rev4 + "\n\n**Revision 3 note.**")
        if key.startswith("mlx"):
            v = f["mlx"][key]
            body = rowsub(body, "Quantization", v["quant_row"])
            body = body.replace(REPOS["mlx4"], repo).replace(
                "ShoeMoney-Qwen4-oQ4e-MTP", f"ShoeMoney-Qwen4-{v['dirname']}"
            )
            body = body.replace(
                "Qwen4-35B-A3B Abliterated (MLX)", f"Qwen4-35B-A3B ({LABEL[key]})"
            )
            body = one(
                body,
                "## Hardware and speed\n",
                "## Hardware and speed\n\n" + v["speed_note"] + "\n",
            )
            body = one(
                body,
                "The merged BF16 folder was quantized with",
                v["build_text"] + "\n\nThe merged BF16 folder was quantized with",
            )
        elif key == "gguf":
            body = rowsub(body, "Download", f["gguf_row"])
            body = one(
                body,
                "### Which quant should I pick?",
                "### Which quant should I pick?\n\n"
                + f["gguf_table"]
                + "\n\nThe table below keeps the original VRAM guidance.\n",
            )
            body = (
                body.replace("Qwen4-35B-A3B-IQ4_XS.gguf", "Qwen4-35B-A3B-Q4_K_M.gguf")
                if False
                else body
            )
            body += "\n\n## Files and SHA-256\n\n" + f["gguf_hashes"] + "\n"
        else:  # bf16
            body = one(
                body,
                "## Quickstart",
                "## Quickstart\n\n"
                + f["bf16_quickstart"]
                + "\n\n## Quickstart (MLX, for reference)",
            )
        (out / f"{key}.md").write_text(head + verbatim + body)
        print("wrote", key, len(head + verbatim + body))


if __name__ == "__main__":
    main()
