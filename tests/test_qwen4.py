# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from heretic.model import Model
from heretic.qwen4 import (
    MappedEmbedding,
    export_local,
    expose_expert_writers,
)


class Qwen4Tests(unittest.TestCase):
    def experts(self) -> Any:
        experts: Any = nn.Module()
        experts.down_proj = nn.Parameter(torch.randn(3, 4, 2))
        experts.gate_up_proj = nn.Parameter(torch.randn(3, 4, 4))
        experts.act_fn = nn.functional.silu
        return experts

    def test_fused_writers_share_storage_and_preserve_routing(self):
        experts = self.experts()
        original = experts.down_proj.detach()
        expose_expert_writers(experts)
        self.assertEqual(experts.writers[0].weight.data_ptr(), original[0].data_ptr())
        inputs = torch.randn(5, 4)
        selected = torch.tensor([[0, 1], [2, 0], [1, 2], [0, 2], [1, 0]])
        weights = torch.rand(5, 2)
        expected = torch.zeros_like(inputs)
        for token in range(5):
            for slot in range(2):
                index = selected[token, slot]
                gate, up = nn.functional.linear(
                    inputs[token], experts.gate_up_proj[index]
                ).chunk(2)
                expected[token] += (
                    nn.functional.linear(nn.functional.silu(gate) * up, original[index])
                    * weights[token, slot]
                )
        torch.testing.assert_close(experts(inputs, selected, weights), expected)

    def layer(self, linear) -> Any:
        layer: Any = nn.Module()
        attention = nn.Module()
        attention.add_module(
            "out_proj" if linear else "o_proj", nn.Linear(8, 4, bias=False)
        )
        layer.add_module("linear_attn" if linear else "self_attn", attention)
        layer.mlp = nn.Module()
        layer.mlp.experts = self.experts()
        expose_expert_writers(layer.mlp.experts)
        layer.mlp.shared_expert = nn.Module()
        layer.mlp.shared_expert.down_proj = nn.Linear(2, 4, bias=False)
        layer.ple = nn.Linear(4, 4)
        layer.attn_hyper_connection = nn.Identity()
        return layer

    def test_discovery_selects_only_writers_on_both_layer_types(self):
        wrapper = Model.__new__(Model)
        layers: Any = nn.ModuleList([self.layer(True), self.layer(False)])
        wrapper.get_layers = lambda: layers  # ty: ignore[invalid-assignment]
        for index, layer in enumerate(layers):
            modules = wrapper.get_layer_modules(index)
            self.assertEqual(len(modules["attn.o_proj"]), 1)
            self.assertEqual(
                modules["mlp.down_proj"],
                [layer.mlp.shared_expert.down_proj, *layer.mlp.experts.writers],
            )
            flattened = [module for group in modules.values() for module in group]
            self.assertNotIn(layer.ple, flattened)
            self.assertNotIn(layer.attn_hyper_connection, flattened)

    def test_mapped_lookup_crosses_shards_without_full_table(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            tables = [
                torch.arange(12, dtype=torch.bfloat16).view(3, 4),
                torch.arange(12, 20, dtype=torch.bfloat16).view(2, 4),
            ]
            keys = ["x.shard_0.weight", "x.shard_1.weight"]
            save_file(dict(zip(keys, tables)), source / "table.safetensors")
            embedding: Any = MappedEmbedding(
                source, dict.fromkeys(keys, "table.safetensors"), "x"
            )
            self.assertEqual(embedding.weight.numel(), 0)
            indices = torch.tensor([[4, 0, 3, 1]])
            torch.testing.assert_close(embedding(indices), torch.cat(tables)[indices])
            with self.assertRaises(IndexError):
                embedding(torch.tensor([5]))

    def test_stock_export_refuses_overwrite_and_preserves_protected_tensors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "source", root / "output"
            source.mkdir()
            model: Any = nn.Module()
            model.model = nn.Module()
            model.model.layers = nn.ModuleList([self.layer(True)])
            layer: Any = model.model.layers[0]
            prefix = "model.language_model.layers.0."
            protected = [
                "model.visual.weight",
                "mtp.weight",
                "lm_head.weight",
                prefix + "ple.untouched",
            ]
            tensors = {key: torch.randn(2, 2) for key in protected}
            tensors.update(
                {
                    prefix + "linear_attn.out_proj.weight": torch.zeros(4, 8),
                    prefix + "mlp.shared_expert.down_proj.weight": torch.zeros(4, 2),
                    prefix + "mlp.experts.down_proj": torch.zeros(3, 4, 2),
                }
            )
            save_file(tensors, source / "model.safetensors")
            (source / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
            )
            tokenizer = Mock(eos_token_id=248046)
            export_local(model, str(source), str(target), tokenizer)
            result = load_file(target / "model.safetensors")
            for key in protected:
                torch.testing.assert_close(result[key], tensors[key], rtol=0, atol=0)
            torch.testing.assert_close(
                result[prefix + "mlp.experts.down_proj"],
                torch.stack([w.weight for w in layer.mlp.experts.writers]),
            )
            with self.assertRaises(ValueError):
                export_local(model, str(source), str(target), tokenizer)
            with self.assertRaises(ValueError):
                export_local(model, str(source), str(source / "nested"), tokenizer)


if __name__ == "__main__":
    unittest.main()
