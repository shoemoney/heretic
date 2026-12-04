# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import cast

import torch
from torch import FloatTensor

from heretic.model import _collapse_flattened_residual_streams
from heretic.qwen4 import capture_mixed_inputs


class FlattenedResidualStreamTests(unittest.TestCase):
    def test_official_capture_uses_gate_output_and_layer_indexing(self):
        class Gate(torch.nn.Module):
            def forward(self, state):
                # Deliberately different from a plain branch mean.
                mixed = state.unflatten(-1, (4, 2)).mean(-2) * 3
                return mixed, state, torch.ones(*state.shape[:-1], 4)

        layers = [SimpleNamespace(attn_hyper_connection=Gate()) for _ in range(2)]
        state = torch.arange(16, dtype=torch.float32).view(1, 2, 8)

        def run():
            for index, layer in enumerate(layers):
                layer.attn_hyper_connection(state + index)

        captured = capture_mixed_inputs(layers, run)
        self.assertEqual(captured.shape, (1, 3, 2))
        torch.testing.assert_close(captured[:, 0], captured[:, 1])
        torch.testing.assert_close(
            captured[:, 2], (state + 1).unflatten(-1, (4, 2)).mean(-2)[:, -1] * 3
        )
        self.assertTrue(
            all(not layer.attn_hyper_connection._forward_hooks for layer in layers)
        )

    def test_capture_removes_hooks_when_run_fails(self):
        layer = SimpleNamespace(attn_hyper_connection=torch.nn.Identity())

        def fail():
            raise RuntimeError("fixture failure")

        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            capture_mixed_inputs([layer], fail)
        self.assertFalse(layer.attn_hyper_connection._forward_hooks)

    def test_collapses_flattened_streams(self) -> None:
        torch.manual_seed(0)
        hidden_states = cast(
            tuple[FloatTensor, ...],
            (
                torch.randn(2, 5, 12),
                torch.randn(2, 5, 12),
                torch.randn(2, 5, 4),
            ),
        )
        config = SimpleNamespace(hidden_size=4, hc_count=3)

        collapsed = _collapse_flattened_residual_streams(hidden_states, config)

        self.assertEqual([h.shape[-1] for h in collapsed], [4, 4, 4])
        self.assertTrue(
            torch.allclose(
                collapsed[0],
                hidden_states[0].unflatten(-1, (3, 4)).mean(-2),
            )
        )
        self.assertIs(collapsed[2], hidden_states[2])

    def test_uses_text_config(self) -> None:
        hidden_states = cast(tuple[FloatTensor, ...], (torch.randn(1, 2, 16),))
        text_config = SimpleNamespace(hidden_size=4, hc_count=4)

        class Config:
            def get_text_config(self) -> SimpleNamespace:
                return text_config

        collapsed = _collapse_flattened_residual_streams(hidden_states, Config())

        self.assertEqual(collapsed[0].shape, (1, 2, 4))

    def test_leaves_single_stream_models_unchanged(self) -> None:
        hidden_states = cast(tuple[FloatTensor, ...], (torch.randn(1, 2, 4),))
        config = SimpleNamespace(hidden_size=4, hc_count=1)

        collapsed = _collapse_flattened_residual_streams(hidden_states, config)

        self.assertIs(collapsed, hidden_states)


if __name__ == "__main__":
    unittest.main()
