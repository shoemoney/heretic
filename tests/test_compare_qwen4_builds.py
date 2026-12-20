"""Offline checks for the standalone Qwen4 comparison script."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

cli = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "qwen4/scripts/compare_qwen4_builds.py")
)


@pytest.mark.parametrize(
    ("probe", "correct", "incorrect"),
    [
        ("reasoning", " Dev\n", "Asha"),
        ("math", "369", "369 or 370"),
        ("code_fix", "range(1, n + 1)", "range(1, n)"),
        (
            "summarisation",
            "Closed Monday, reopened Thursday.",
            "Closed Monday, reopened Friday.",
        ),
        ("instruction_following", "green\r\nBLUE", "Green\nBLUE"),
        ("factual", "W", "w"),
    ],
)
def test_quality_checker(probe, correct, incorrect):
    assert cli["check_answer"](probe, correct)
    assert not cli["check_answer"](probe, incorrect)


@pytest.mark.parametrize("tokens", [None, 9])
def test_stream_metrics_with_fake_tool_call(monkeypatch, tokens):
    chunks = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {
            "choices": [
                {"delta": {"tool_calls": [{"function": {"name": "get_weather"}}]}}
            ]
        },
        {"choices": [{"delta": {"tool_calls": [{"function": {"arguments": "{}"}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"completion_tokens": tokens}},
    ]
    body = (
        "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        + "data: [DONE]\n\n"
    )
    ticks = iter([10, 12, 14])
    monkeypatch.setitem(
        cli["measure_speed"].__globals__,
        "time",
        SimpleNamespace(perf_counter=lambda: next(ticks)),
    )

    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        assert json.loads(request.content)["stream_options"] == {"include_usage": True}
        return httpx.Response(200, text=body)

    with httpx.Client(
        base_url="http://fake.test/v1/", transport=httpx.MockTransport(respond)
    ) as client:
        result = cli["measure_speed"](client, {"model": "fake"})
    assert result == {
        "ttft_seconds": 2,
        "decode_tokens_per_second": None if tokens is None else 4,
        "completion_tokens": tokens,
        "finish_reason": "tool_calls",
    }
