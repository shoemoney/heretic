"""Synthetic SQLite and legacy OpenCode sessions for the standalone audit."""

import json
import runpy
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

CLI = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "qwen4/scripts/opencode_tool_audit.py")
)
START = CLI["milliseconds"](CLI["SINCE"])
SECRET = "synthetic-private-file-and-prompt"


def assistant(parent="msg_01", **fields):
    return {
        "role": "assistant",
        "parentID": parent,
        "providerID": "wick",
        "modelID": "Tina",
        **fields,
    }


def tool(name, status, **state):
    return {"type": "tool", "tool": name, "state": {"status": status, **state}}


def text(value):
    return {"type": "text", "text": value}


def session_rows():
    edit = {"filePath": SECRET, "oldString": SECRET, "newString": "replacement"}
    return [
        (START - 1, "msg_01", {"role": "user"}, [text(f"Please edit {SECRET}")]),
        (
            START,
            "msg_02",
            assistant(time={"ttftMs": 120}),
            [
                text(f"<think>{SECRET}</think>"),
                tool(
                    "edit",
                    "error",
                    input=edit,
                    error=f"Could not find oldString in {SECRET}",
                ),
                {"type": "step-finish", "tokens": {"output": 7}},
                {"type": "step-finish", "tokens": {"output": 11}},
            ],
        ),
        (
            START + 1,
            "msg_03",
            assistant(tokens={"output": 6}),
            [
                tool("read", "completed", input={"filePath": SECRET}),
                tool("edit", "completed", input=edit),
                tool(
                    "invalid",
                    "completed",
                    input={"tool": SECRET, "error": "No such tool"},
                ),
                tool("bash", "error", input={}, error="Invalid arguments"),
                tool("read", "error", input={}, raw="{"),
                tool(
                    "bash", "completed", input={"command": SECRET}, metadata={"exit": 1}
                ),
            ],
        ),
        (
            START + 2,
            "msg_04",
            {"role": "user", "toolChoice": "required"},
            [text(SECRET)],
        ),
        (
            START + 3,
            "msg_05",
            assistant("msg_04", tokens={"output": 12}),
            [
                {"type": "reasoning", "text": "<think>private</think>"},
                text("I will proceed."),
            ],
        ),
        (START + 4, "msg_06", {**assistant("msg_04"), "modelID": "Tina-OC"}, []),
        (START + 5, "msg_07", {**assistant(), "modelID": "other"}, []),
        (START + 6, "msg_08", assistant(), []),
    ]


def write_legacy(root, rows):
    messages = root / "storage/message/ses_1"
    messages.mkdir(parents=True)
    for created, key, info, parts in rows:
        (messages / f"{key}.json").write_text(
            json.dumps(
                {
                    "time": {"created": created, **info.get("time", {})},
                    **{k: v for k, v in info.items() if k != "time"},
                }
            )
        )
        directory = root / "storage/part" / key
        directory.mkdir(parents=True)
        for number, part in enumerate(parts):
            (directory / f"{number:02}.json").write_text(json.dumps(part))


def write_sqlite(db, rows):
    db.executescript("""
        CREATE TABLE message (id TEXT, session_id TEXT, time_created INT, data TEXT);
        CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, data TEXT);
    """)
    for created, key, info, parts in rows:
        db.execute(
            "INSERT INTO message VALUES (?, 'ses_1', ?, ?)",
            (key, created, json.dumps(info)),
        )
        db.executemany(
            "INSERT INTO part VALUES (?, ?, 'ses_1', ?)",
            ((f"{key}-{n:02}", key, json.dumps(part)) for n, part in enumerate(parts)),
        )
    db.commit()


@pytest.mark.parametrize("layout", ["sqlite_wal", "legacy"])
def test_aggregate_and_privacy(tmp_path, capsys, layout):
    with closing(
        sqlite3.connect(":memory:" if layout == "legacy" else tmp_path / "opencode.db")
    ) as db:
        if layout == "legacy":
            write_legacy(tmp_path, session_rows())
        else:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA wal_autocheckpoint=0")
            write_sqlite(db, session_rows())
        before = {path: path.read_bytes() for path in tmp_path.glob("opencode.db*")}
        args = ["--data-dir", str(tmp_path), "--until", "2026-12-04T21:40:00.006-06:00"]
        assert CLI["main"](args) == 0
        out = capsys.readouterr().out
        assert SECRET not in out
        assert "filePath" not in out
        json_report, table = out.split("\n\n", 1)
        models = json.loads(json_report)["models"]
        tina = models["wick/Tina"]
        assert models["wick/Tina-OC"]["turns"] == 1
        assert models["wick/Tina-OC"]["ttft_ms"]["mean"] is None
        assert tina["turns"] == 3
        assert tina["tool_calls"] == 7
        assert tina["malformed_by_category"] == {
            "unparseable_json": 1,
            "unknown_tool": 1,
            "schema_invalid_args": 1,
        }
        assert tina["tool_errors_by_tool"] == {"edit": 1, "bash": 2, "read": 1}
        assert tina["malformed_or_failed_tool_calls"] == 5
        assert tina["edit_string_match_failures"] == tina["edit_retries"] == 1
        assert tina["tool_expected_turns"] == 2
        assert tina["expected_no_tool_turns"] == tina["preamble_before_tool_turns"] == 1
        assert tina["output_tokens_per_turn"] == {
            "recorded": 3,
            "mean": 12,
            "min": 6,
            "max": 18,
        }
        assert tina["think_leak_turns"] == 1
        assert tina["ttft_ms"]["mean"] == 120
        assert "**Verdict** — LoRA warranted" in table
        assert CLI["main"]([*args, "--dry-run", "--model", "wick/Tina"]) == 0
        dry_run = json.loads(capsys.readouterr().out)
        assert set(dry_run) == {"wick/Tina"}
        assert all(type(value) is int for value in dry_run["wick/Tina"].values())
        assert {
            path: path.read_bytes() for path in tmp_path.glob("opencode.db*")
        } == before


@pytest.mark.parametrize(
    ("count", "retry", "verdict"),
    [
        (20, False, "LoRA warranted"),
        (21, False, "not warranted"),
        (10, True, "LoRA warranted"),
        (11, True, "not warranted"),
    ],
)
def test_verdict_thresholds(count, retry, verdict):
    calls = [
        tool("read", "completed", input={"filePath": "example"}) for _ in range(count)
    ]
    if retry:
        edit = {"filePath": "example", "oldString": "x", "newString": "y"}
        calls = [tool("edit", "completed", input=edit) for _ in range(count)]
        # Isolate the retry threshold from the overall call error rate.
        calls[0] = tool(
            "edit", "error", input=edit, error="Found multiple matches for oldString"
        )
        calls.extend(
            tool("read", "completed", input={"filePath": "example"}) for _ in range(20)
        )
    else:
        calls[0] = tool("read", "error", input={"filePath": "example"})
    rows = [("ses_1", "msg_01", START, assistant(), lambda _: calls, {})]
    assert CLI["audit"](rows, ["wick/Tina"])["wick/Tina"]["verdict"] == verdict


@pytest.mark.parametrize(
    ("entry", "value"), [("", "audit"), ("2", "counts"), ("q", None)]
)
def test_menu(monkeypatch, capsys, entry, value):
    monkeypatch.setattr("builtins.input", lambda: entry)
    assert CLI["menu"]() == value
    assert "[1] Run audit (recommended, Enter)" in capsys.readouterr().err
