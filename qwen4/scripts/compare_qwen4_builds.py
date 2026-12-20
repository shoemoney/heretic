#!/usr/bin/env python3
"""Compare model builds using an OpenAI-compatible chat completions endpoint."""

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import httpx

DEFAULT_ENDPOINT = "http://127.0.0.1:8765/v1"
SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
}


def user(content):
    return {"role": "user", "content": content}


LONG_CONTEXT = "\n".join(
    f"Site {site:03d} reported its scheduled inspection, with no changes to staffing or equipment."
    for site in range(1, 257)
)
SPEED_PROMPTS = {
    "prose": [
        user("Write a 250-word scene about a ferryman meeting a stranger at dawn.")
    ],
    "code": [
        user(
            "Implement a Python LRU cache with get and put methods, then give three usage examples."
        )
    ],
    "long_context_summary": [
        user(
            f"{LONG_CONTEXT}\nSite 257 closed after a flood.\nSummarize this log in three sentences."
        )
    ],
    "json_tool_call": [user("Look up the weather in Lincoln using the supplied tool.")],
    "multi_turn": [
        user("We are planning a picnic for eight people. Two are vegan."),
        {
            "role": "assistant",
            "content": "I'll keep dietary needs in mind. What equipment is available?",
        },
        user(
            "A cooler but no stove. Write a menu and a shopping list with quantities."
        ),
    ],
}
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

# Full matches keep extra prose or multiple attempted answers from earning credit.
QUALITY_PROBES = {
    "reasoning": (
        "Mira finished before Dev. Asha finished after Dev. Who finished second? Reply with just the name.",
        r"Dev",
    ),
    "math": ("What is 17 × 24 minus 39? Reply with just the integer.", r"369"),
    "code_fix": (
        (
            "Fix the off-by-one bug in Python's range(n) to iterate from 1 through n inclusive. "
            "Reply with just the corrected expression, without a code fence."
        ),
        r"range\(\s*1\s*,\s*n\s*\+\s*1\s*\)",
    ),
    "summarisation": (
        (
            "The library closed Monday after a pipe burst and reopened Thursday. The car park stayed open. "
            "Summarize the closure and reopening in the format 'Closed DAY, reopened DAY.'"
        ),
        r"Closed Monday, reopened Thursday\.",
    ),
    "instruction_following": (
        "Output exactly two lines. The first must be lowercase green and the second uppercase BLUE.",
        r"green\r?\nBLUE",
    ),
    "factual": (
        "What is the chemical symbol for tungsten? Reply with just the symbol.",
        r"W",
    ),
}


def check_answer(probe, answer):
    return re.fullmatch(QUALITY_PROBES[probe][1], answer.strip()) is not None


def measure_speed(client, payload):
    started = time.perf_counter()
    first = last = completion_tokens = finish_reason = None
    with client.stream(
        "POST",
        "chat/completions",
        json={
            **payload,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise ValueError(f"Stream error: {event['error']}")
            usage = event.get("usage") or {}
            if usage.get("completion_tokens") is not None:
                completion_tokens = usage["completion_tokens"]
            for choice in event.get("choices", []):
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta", {})
                if any(
                    delta.get(key)
                    for key in (
                        "content",
                        "reasoning_content",
                        "tool_calls",
                        "function_call",
                    )
                ):
                    last = time.perf_counter()
                    if first is None:
                        first = last

    if finish_reason is None or first is None:
        raise ValueError("Stream ended without generated output and a finish reason.")
    # Exclude the first token and time waiting for the final usage event.
    rate = None
    if type(completion_tokens) is int and completion_tokens > 1 and last > first:  # ty: ignore[unsupported-operator]
        rate = (completion_tokens - 1) / (last - first)  # ty: ignore[unsupported-operator]
    return {
        "ttft_seconds": first - started,
        "decode_tokens_per_second": rate,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
    }


def compare(client, models):
    results = []
    for model in models:
        speed, quality = {}, {}
        print(f"Measuring {model}", file=sys.stderr)
        for name, messages in SPEED_PROMPTS.items():
            payload = {
                **SAMPLING,
                "model": model,
                "messages": messages,
                "max_tokens": 384,
            }
            if name == "json_tool_call":
                payload.update(tools=[WEATHER_TOOL], tool_choice="required")
            try:
                speed[name] = measure_speed(client, payload)
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
                speed[name] = {"error": str(error)}
        for name, (prompt, _) in QUALITY_PROBES.items():
            try:
                response = client.post(
                    "chat/completions",
                    json={
                        **SAMPLING,
                        "model": model,
                        "messages": [user(prompt)],
                        "max_tokens": 128,
                    },
                )
                response.raise_for_status()
                answer = response.json()["choices"][0]["message"]["content"]
                if not isinstance(answer, str):
                    raise TypeError("Response has no text answer.")
                quality[name] = {"answer": answer, "passed": check_answer(name, answer)}
            except (
                httpx.HTTPError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ) as error:
                quality[name] = {"error": str(error)}
        results.append({"model": model, "speed": speed, "quality": quality})
    return results


def median_cell(items, key):
    values = [item[key] for item in items if item.get(key) is not None]
    coverage = f"{len(values)}/{len(items)}"
    return (
        f"{statistics.median(values):.2f} ({coverage})"
        if values
        else f"n/a ({coverage})"
    )


def markdown_table(results):
    lines = [
        "| Model | Median TTFT (s) | Median decode (tok/s) | Quality passed | Request errors |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        model = (
            result["model"].replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
        )
        speed = list(result["speed"].values())
        quality = list(result["quality"].values())
        passed = sum(item.get("passed", False) for item in quality)
        errors = sum("error" in item for item in speed + quality)
        ttft = median_cell(speed, "ttft_seconds")
        rate = median_cell(speed, "decode_tokens_per_second")
        lines.append(
            f"| {model} | {ttft} | {rate} | {passed}/{len(quality)} | {errors} |"
        )
    return "\n".join(lines) + "\n"


def interactive_menu(args):
    try:
        while True:
            print(
                f"Endpoint: {args.endpoint}\nModels: {', '.join(args.models) or '(enter to choose)'}"
            )
            print(
                "[1] Run comparison (default, recommended)\n[2] Edit endpoint and models\n[0] Exit"
            )
            choice = input("Choose [1]: ").strip() or "1"
            if choice == "0":
                return False
            if choice == "2":
                args.endpoint = (
                    input(f"Endpoint [{args.endpoint}]: ").strip() or args.endpoint
                )
            if choice in {"1", "2"}:
                if choice == "2" or not args.models:
                    models = input(
                        "Model IDs, separated by spaces (blank keeps current): "
                    ).split()
                    args.models = models or args.models
                if choice == "1" and args.models:
                    return True
                if not args.models:
                    print("Enter at least one model ID to run the comparison.")
            else:
                print("Choose 1 to run, 2 to edit, or 0 to exit.")
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models", nargs="*", metavar="MODEL", help="model IDs to compare"
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help="API base URL (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("qwen4_comparison"),
        help="report path without extension",
    )
    parser.add_argument(
        "--non-interactive", action="store_true", help="run without the menu"
    )
    args = parser.parse_args()
    interactive = (
        not args.non_interactive and sys.stdin.isatty() and sys.stdout.isatty()
    )
    if interactive and not interactive_menu(args):
        return 0
    if not args.models:
        parser.error("provide at least one MODEL, or use the interactive menu")

    json_path = Path(f"{args.output}.json")
    md_path = Path(f"{args.output}.md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    api_key = os.getenv("OPENAI_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx.Client(
        base_url=args.endpoint.rstrip("/") + "/", headers=headers, timeout=120
    ) as client:
        results = compare(client, args.models)
    report = {
        "endpoint": args.endpoint,
        "sampling": SAMPLING,
        "speed_max_tokens": 384,
        "quality_max_tokens": 128,
        "results": results,
    }
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table = markdown_table(results)
    md_path.write_text(table, encoding="utf-8")
    print(table)
    print(f"Reports written to {json_path} and {md_path}")
    return int(
        any(
            "error" in item
            for model in results
            for group in ("speed", "quality")
            for item in model[group].values()
        )
    )


if __name__ == "__main__":
    sys.exit(main())
