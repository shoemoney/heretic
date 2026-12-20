# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local, text-only Qwen4-MoE loading and lossless stock-layout export.

The PLE embedding is immutable and file backed. CPU placement alone would still
consume Apple's unified memory. Never call model.to() on this mixed-device model.
"""

import json
import shutil
from pathlib import Path
from types import MethodType
from typing import Any, cast

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn


class MappedEmbedding(nn.Module):
    """Gather rows from checkpoint shards without materializing the full table."""

    def __init__(self, source: Path, weight_map: dict[str, str], prefix: str):
        super().__init__()
        # Transformers uses weight.device to place lookup indices. This sentinel
        # is deliberately not the 41 GB table and must never be exported.
        self.register_buffer("weight", torch.empty(0, dtype=torch.bfloat16))
        self.tables = []
        self.maps = {}
        keys = sorted(
            (k for k in weight_map if k.startswith(prefix + ".shard_")),
            key=lambda k: int(k.split(".shard_")[1].split(".")[0]),
        )
        if not keys:
            raise ValueError("Qwen4 checkpoint has no sharded PLE embedding")
        for key in keys:
            path = source / weight_map[key]
            with path.open("rb") as handle:
                header_size = int.from_bytes(handle.read(8), "little")
                header = json.loads(handle.read(header_size))
            entry = header[key]
            if entry["dtype"] != "BF16":
                raise ValueError("Mapped PLE requires BF16 source weights")
            if path not in self.maps:
                self.maps[path] = torch.from_file(
                    str(path), shared=False, size=path.stat().st_size, dtype=torch.uint8
                )
            mapping = self.maps[path]
            start, end = entry["data_offsets"]
            self.tables.append(
                mapping[8 + header_size + start : 8 + header_size + end]
                .view(torch.bfloat16)
                .view(entry["shape"])
            )
        self.rows = [table.shape[0] for table in self.tables]

    def forward(self, indices):
        flat = indices.cpu().flatten()
        result = torch.empty(
            flat.numel(), self.tables[0].shape[1], dtype=torch.bfloat16
        )
        start = 0
        for table, count in zip(self.tables, self.rows):
            mask = (flat >= start) & (flat < start + count)
            result[mask] = table[flat[mask] - start]
            start += count
        if bool(((flat < 0) | (flat >= start)).any()):
            raise IndexError("PLE row outside mapped table")
        return result.view(*indices.shape, -1)


def expose_expert_writers(experts):
    """Expose fused expert slices as Linear modules for Heretic's LoRA path.

    Views share the original storage; only the down projections receive adapters.
    Export stacks them back into the original fused tensor.
    """
    weight = experts.down_proj
    experts.writers = nn.ModuleList()
    for matrix in weight.unbind(0):
        writer = nn.Linear(matrix.shape[1], matrix.shape[0], bias=False, device="meta")
        writer.weight = nn.Parameter(matrix, requires_grad=False)
        experts.writers.append(writer)
    del experts.down_proj

    def forward(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states)
        for index, writer in enumerate(self.writers):
            tokens, slots = torch.where(top_k_index == index)
            if tokens.numel() == 0:
                continue
            gate, up = nn.functional.linear(
                hidden_states[tokens], self.gate_up_proj[index]
            ).chunk(2, -1)
            output = writer(self.act_fn(gate) * up)
            result.index_add_(
                0,
                tokens,
                (output * top_k_weights[tokens, slots, None]).to(result.dtype),
            )
        return result

    experts.forward = MethodType(forward, experts)


def capture_mixed_inputs(layers, run):
    """Return [batch, 1 + layers, hidden], preserving Heretic's index convention.

    Entry zero duplicates the first mixed input; layer i uses entry i+1. Hooks
    observe the actual gated, normalized input after PLE, never a branch mean.
    """
    captured: list[Any] = [None] * len(layers)
    handles = []

    def hook_for(index):
        def hook(module, args, output):
            captured[index] = output[0][:, -1, :].detach().float().cpu()

        return hook

    try:
        for index, layer in enumerate(layers):
            handles.append(
                layer.attn_hyper_connection.register_forward_hook(hook_for(index))
            )
        run()
    finally:
        for handle in handles:
            handle.remove()
    if any(value is None for value in captured):
        raise RuntimeError("Not all Qwen4 residual gates were observed")
    return torch.stack([captured[0], *captured], dim=1)


def _core(model):
    from peft import PeftModel

    return model.base_model.model if isinstance(model, PeftModel) else model


def capture_stream_means(model, run):
    """Return [batch, 1 + layers, hidden]: last-token residual stream, mean of the 4 streams.

    Entry 0 is the embedding stream (input of layer 0); entry i+1 is the stream after
    layer i, matching Heretic's convention. The directions written by the layers live in
    this raw stream space; the gated, normalised mixed input does not carry them
    (measured on the real checkpoint: ablating mixed-input directions removed almost no
    refusals, raw-stream directions did).
    """
    model = _core(model)
    layers = model.model.layers
    captured = {}
    handles = []

    def hook_for(key):
        def hook(module, args):
            hyper = args[0][:, -1, :].detach().float()
            captured[key] = hyper.unflatten(-1, (-1, module_hidden)).mean(1).cpu()

        return hook

    module_hidden = model.config.hidden_size
    try:
        for index, layer in enumerate(layers):
            handles.append(
                layer.attn_hyper_connection.register_forward_pre_hook(hook_for(index))
            )
        handles.append(
            model.model.hyper_connection_mixer.register_forward_pre_hook(
                hook_for(len(layers))
            )
        )
        run()
    finally:
        for handle in handles:
            handle.remove()
    if len(captured) != len(layers) + 1:
        raise RuntimeError("Not all Qwen4 residual streams were observed")
    return torch.stack([captured[i] for i in range(len(layers) + 1)], dim=1)


def install_embedding_ablation(model, direction, weight):
    """Remove `weight` times the direction from every token embedding (hook, reversible)."""
    embed = _core(model).model.embed_tokens
    v = direction.to(embed.weight.device, torch.float32)

    def hook(module, args, output):
        out = output.float()
        return (out - weight * (out @ v).unsqueeze(-1) * v).to(output.dtype)

    return embed.register_forward_hook(hook)


def load_local(source: str | Path, device: str):
    """Load only language weights, one tensor at a time, without a BF16 CPU copy."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen4MoeForCausalLM

    source = Path(source).resolve()
    config = AutoConfig.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
    text_config = config.get_text_config()
    text_config._name_or_path = str(source)
    text_config._attn_implementation = "eager"
    index = json.loads((source / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    with init_empty_weights(include_buffers=False):
        model = Qwen4MoeForCausalLM(text_config)
    # Construct nonpersistent RoPE and hash buffers on CPU, move small buffers
    # independently; never transfer the mapped embedding or all weights at once.
    for layer_index, layer in enumerate(cast(Any, model.model).layers):
        if layer.ple is not None:
            prefix = f"model.language_model.layers.{layer_index}.ple.ple_embedding.ngram_embedding"
            layer.ple.ple_embedding.ngram_embedding = MappedEmbedding(
                source, weights, prefix
            )
    expected = dict(model.named_parameters())
    loaded = set()
    by_file = {}
    for name, filename in weights.items():
        local = (
            "model." + name.removeprefix("model.language_model.")
            if name.startswith("model.language_model.")
            else name
        )
        if local in expected:
            by_file.setdefault(filename, []).append((name, local))
    for filename, entries in by_file.items():
        with safe_open(source / filename, framework="pt", device="cpu") as handle:
            for original, local in entries:
                tensor = handle.get_tensor(original).to(device=device)
                parent, leaf = local.rsplit(".", 1)
                model.get_submodule(parent)._parameters[leaf] = nn.Parameter(
                    tensor, requires_grad=False
                )
                loaded.add(local)
    missing = set(expected) - loaded
    if missing:
        raise ValueError(f"Missing Qwen4 parameters: {sorted(missing)}")
    for name, buffer in list(model.named_buffers()):
        if ".ngram_embedding." not in name:
            parent, leaf = name.rsplit(".", 1)
            model.get_submodule(parent)._buffers[leaf] = buffer.to(device)
    for layer in cast(Any, model.model).layers:
        expose_expert_writers(layer.mlp.experts)
    model.eval()
    return model


def export_local(
    model, source: str | Path, destination: str | Path, tokenizer, embed_edit=None
):
    """Preserve every original tensor except the explicitly selected writers.

    Stream one source shard at a time. Vision, MTP, PLE and tokenizer code are
    copied as data, never executed. No runtime sentinel or split layout escapes.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination == source or source in destination.parents or destination.exists():
        raise ValueError("Export needs a new directory outside the source model")
    destination.mkdir(parents=True)
    for path in source.iterdir():
        if path.is_file() and path.suffix != ".safetensors":
            shutil.copy2(path, destination / path.name)
        elif path.is_dir() and path.name == "tokenizer-compat":
            shutil.copytree(path, destination / path.name)
    index = json.loads((source / "model.safetensors.index.json").read_text())
    replacements = {}
    for i, layer in enumerate(model.model.layers):
        prefix = f"model.language_model.layers.{i}."
        attention = (
            "linear_attn.out_proj"
            if hasattr(layer, "linear_attn")
            else "self_attn.o_proj"
        )
        replacements[prefix + attention + ".weight"] = layer.get_submodule(
            attention
        ).weight
        replacements[prefix + "mlp.shared_expert.down_proj.weight"] = (
            layer.mlp.shared_expert.down_proj.weight
        )
        replacements[prefix + "mlp.experts.down_proj"] = layer.mlp.experts.writers
    for filename in sorted(set(index["weight_map"].values())):
        with safe_open(source / filename, framework="pt", device="cpu") as handle:
            tensors = {}
            for name in handle.keys():  # noqa: SIM118 - safe_open is not a dict
                value = replacements.get(name)
                if isinstance(value, nn.ModuleList):
                    value = torch.stack(
                        [writer.weight.detach().cpu() for writer in value]
                    )
                elif value is not None:
                    value = value.detach().cpu().contiguous()
                tensors[name] = handle.get_tensor(name) if value is None else value
                if (
                    embed_edit is not None
                    and name == "model.language_model.embed_tokens.weight"
                ):
                    v, lam = embed_edit
                    w = tensors[name].float()
                    v = v.float().cpu()
                    tensors[name] = (w - lam * (w @ v).unsqueeze(-1) * v).to(
                        tensors[name].dtype
                    )
            save_file(tensors, destination / filename, metadata=handle.metadata())
        del tensors
    tokenizer.save_pretrained(destination / "tokenizer-compat")
    generation_path = destination / "generation_config.json"
    generation = (
        json.loads(generation_path.read_text()) if generation_path.exists() else {}
    )
    generation["eos_token_id"] = tokenizer.eos_token_id
    generation_path.write_text(json.dumps(generation, indent=2) + "\n")
