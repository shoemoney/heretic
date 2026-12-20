"""Verify a local Muse checkpoint or merged export without loading the weights."""

import json
import sys
import tomllib
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor


def verify(root: Path) -> None:
    config = AutoConfig.from_pretrained(root)
    if config.model_type != "muse_glimmer":
        raise ValueError("Expected a Muse Glimmer checkpoint")
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
    expected = model.state_dict()
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())["weight_map"]
    else:
        index = dict.fromkeys(expected, "model.safetensors")
    if set(index) != set(expected):
        raise ValueError("The tensor index does not match the model architecture")
    seen = set()
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid shard name {shard!r}")
        with safe_open(root / shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():  # noqa: SIM118 (safe_open is not iterable)
                if index.get(key) != shard:
                    raise ValueError(f"Unexpected tensor in {shard}: {key}")
                tensor = handle.get_slice(key)
                if tensor.get_shape() != list(expected[key].shape):
                    raise ValueError(f"Incorrect shape for {key}")
                if tensor.get_dtype() != "BF16":
                    raise ValueError(
                        f"Expected BF16 for {key}, got {tensor.get_dtype()}"
                    )
                seen.add(key)
    if seen != set(expected):
        raise ValueError("Missing tensors in the checkpoint")

    stops = json.loads((root / "generation_config.json").read_text())["eos_token_id"]
    if stops != [200001, 200008]:
        raise ValueError("Expected both end-of-text and end-of-turn stop tokens")
    tokenizer = AutoProcessor.from_pretrained(root).tokenizer
    pilot = tomllib.loads(Path(__file__).with_name("pilot.toml").read_text())
    messages = [{"role": "user", "content": "What is 1+1?"}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    completed = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": "Two."}], tokenize=False
    )
    if prompt + pilot["response_prefix"] + "Two.<|eot|>" != completed:
        raise ValueError("The pilot prefix does not match a direct assistant reply")
    print(
        f"Verified {len(seen)} BF16 tensors, processor, reply prefix and stop tokens."
    )


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] in {"-h", "--help"}:
        print("Usage: python verify.py CHECKPOINT_DIR  |  Ctrl+C to cancel")
        sys.exit(0 if len(sys.argv) == 2 else 2)
    verify(Path(sys.argv[1]))
