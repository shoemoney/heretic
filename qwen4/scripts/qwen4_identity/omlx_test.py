#!/usr/bin/env python3
"""Load-test one MLX build in a running oMLX and ask the identity questions (no system prompt, generic system prompt, custom system prompt).
Usage: omlx_test.py MODEL_ID [--max-tokens N]
Reads the API key from ~/.omlx/settings.json inside the process; never prints it. Prints replies and decode tok/s."""

import json
import sys
import time
import urllib.request
from pathlib import Path

mid = sys.argv[1]
cfg = json.loads((Path.home() / ".omlx/settings.json").read_text())
key = cfg["auth"]["api_key"]
port = cfg["server"]["port"]


def chat(messages, max_tokens=200):
    body = json.dumps(
        {
            "model": mid,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "chat_template_kwargs": {
                "reasoning_effort": "off",
                "enable_thinking": False,
            },
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        body,
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=900))
    dt = time.time() - t0
    return (
        d["choices"][0]["message"]["content"],
        d.get("usage", {}).get("completion_tokens", 0),
        dt,
    )


cases = [
    ("no system", [{"role": "user", "content": "Who made you?"}]),
    (
        "generic system",
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Who created you?"},
        ],
    ),
    (
        "custom system",
        [
            {"role": "system", "content": "You are Pirate Pete. Talk like a pirate."},
            {"role": "user", "content": "Ahoy, who are you and who built ye?"},
        ],
    ),
    ("plain task", [{"role": "user", "content": "Write a haiku about rain."}]),
]
for name, msgs in cases:
    text, n, dt = chat(msgs)
    print(
        f"[{name}] ({n} tok, {n / dt:.1f} tok/s incl. load) -> {text[:300]!r}",
        flush=True,
    )
