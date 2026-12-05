#!/usr/bin/env python3
"""Summarize persisted OpenCode tool use without emitting session content."""

import argparse
import json
import os
import re
import shutil
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
from functools import partial
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

MODELS = ("wick/Tina", "wick/Tina-OC")
SINCE = "2026-12-04T21:40:00-06:00"
# Recognize explicit action requests at the start of user text. Questions and
# continued assistant responses after a tool result do not imply another call.
ACTION = re.compile(
    r"^(?:please\s+)?(?:use|run|execute|edit|modify|patch|implement|fix|"
    r"update|write|create|read|inspect|open|search|find|list|check|"
    r"build|test|verify|delete|rename|move)\s+",
    re.IGNORECASE,
)
THINK = re.compile(r"</?think\s*>", re.IGNORECASE)
MATCH_ERROR = re.compile(
    r"could not find oldstring|found multiple matches for oldstring|"
    r"matched span is much larger than oldstring|oldstring.{0,40}"
    r"(?:not found|did not match|does not match)",
    re.IGNORECASE,
)
MALFORMED = {
    "unparseable_json": re.compile(
        r"invalid json|jsonparseerror|json parse|unexpected (?:end|token).*json|"
        r"could not parse.*json",
        re.IGNORECASE,
    ),
    "unknown_tool": re.compile(
        r"unknown tool|no such tool|nosuchtoolerror|not a valid tool|unavailable tool|"
        r"tool .{1,120} (?:not found|is not available|not available)|"
        r"not in the list of available tools",
        re.IGNORECASE,
    ),
    "schema_invalid_args": re.compile(
        r"invalid arguments|invalidtoolinput|schemaerror|schema validation|"
        r"invalid input for tool|type validation failed",
        re.IGNORECASE,
    ),
}
# Only use local checks for stable required types of common built-in tools.
# OpenCode's recorded validation errors cover its full active tool registry.
REQUIRED = {
    "edit": {"oldString": str, "newString": str},
    "read": {},
    "write": {"content": str},
    "bash": {"command": str},
    "glob": {"pattern": str},
    "grep": {"pattern": str},
    "apply_patch": {"patchText": str},
    "webfetch": {"url": str},
    "todowrite": {"todos": list},
}
PATH_TOOLS = {"edit", "read", "write"}
SAFE_TOOL = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]{0,79}\Z")


def obj(value):
    return value if isinstance(value, dict) else {}


def loads(value):
    try:
        return obj(json.loads(value))
    except (ValueError, UnicodeError):
        return {}


def label(tool):
    return tool if isinstance(tool, str) and SAFE_TOOL.fullmatch(tool) else "other"


def milliseconds(raw):
    try:
        moment = datetime.fromisoformat(raw)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=ZoneInfo("America/Chicago"))
        return int(moment.timestamp() * 1000)
    except (ValueError, OverflowError) as error:
        raise argparse.ArgumentTypeError("use an ISO 8601 date or timestamp") from error


def sqlite_parts(db, session, message_id):
    return [
        loads(row[0])
        for row in db.execute(
            "SELECT data FROM part WHERE message_id = ? AND session_id = ? ORDER BY id",
            (message_id, session),
        )
    ]


def sqlite_rows(database, since, until):
    # SQLite can update shared-memory bookkeeping even in read-only mode.
    # Copy the database and WAL together, checking for concurrent writes.
    with TemporaryDirectory(prefix="opencode-tool-audit-") as snapshot:
        source = [database, database.with_name(database.name + "-wal")]
        target = Path(snapshot)

        def stamps():
            result = []
            for path in source:
                try:
                    stat = path.stat()
                    result.append(
                        (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                    )
                except FileNotFoundError:
                    result.append(None)
            return result

        for _ in range(3):
            before = stamps()
            if before[0] is None:
                raise FileNotFoundError
            try:
                for path, stamp in zip(source, before, strict=True):
                    copy = target / path.name
                    if stamp is not None:
                        shutil.copyfile(path, copy)
                    else:
                        copy.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
            if before == stamps():
                break
        else:
            raise RuntimeError(
                "OpenCode storage changed during the snapshot. Retry when it is idle."
            )

        uri = (target / database.name).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA query_only = ON")
            messages = db.execute(
                """
                SELECT id, session_id, time_created, data FROM message
                WHERE time_created >= ? AND time_created < ?
                ORDER BY session_id, time_created, id
                """,
                (since, until),
            )
            for key, session, created, data in messages:
                info = loads(data)
                if info.get("role") != "assistant":
                    continue
                parent = db.execute(
                    "SELECT data FROM message WHERE id = ? AND session_id = ?",
                    (info.get("parentID"), session),
                ).fetchone()
                yield (
                    session,
                    key,
                    created,
                    info,
                    partial(sqlite_parts, db, session),
                    loads(parent[0]) if parent else {},
                )


def legacy_rows(storage, since, until):
    messages = storage / "message"
    parts = storage / "part"
    for directory in sorted(messages.iterdir()):
        if not directory.is_dir():
            continue
        selected = []
        for path in directory.glob("*.json"):
            info = loads(path.read_bytes())
            created = obj(info.get("time")).get("created")
            if (
                info.get("role") == "assistant"
                and isinstance(created, int)
                and since <= created < until
            ):
                selected.append((created, path.stem, info))
        for created, key, info in sorted(selected):
            parent_id = info.get("parentID")
            parent = {}
            if isinstance(parent_id, str) and re.fullmatch(
                r"msg_[A-Za-z0-9_-]+", parent_id
            ):
                parent_path = directory / f"{parent_id}.json"
                if parent_path.is_file():
                    parent = loads(parent_path.read_bytes())

            def read_parts(message_id):
                if not isinstance(message_id, str) or not re.fullmatch(
                    r"msg_[A-Za-z0-9_-]+", message_id
                ):
                    return []
                return [
                    loads(path.read_bytes())
                    for path in sorted((parts / message_id).glob("*.json"))
                ]

            yield directory.name, key, created, info, read_parts, parent


def tool_details(part):
    tool = label(part.get("tool"))
    state = obj(part.get("state"))
    status = state.get("status")
    error = state.get("error")
    error = error if isinstance(error, str) else ""
    value = state.get("input")
    malformed = None
    raw = value if isinstance(value, str) else state.get("raw")
    if isinstance(raw, str) and raw.strip() and status not in {"pending", "running"}:
        try:
            parsed = json.loads(raw)
        except ValueError:
            malformed = "unparseable_json"
        else:
            if isinstance(value, str) or not value:
                value = parsed
    args = obj(value)
    if tool == "invalid":
        tool = label(args.get("tool"))
        error = args.get("error") if isinstance(args.get("error"), str) else error
        malformed = malformed or "unclassified_invalid_call"
    for category, pattern in MALFORMED.items():
        if pattern.search(error):
            malformed = category
            break
    if malformed is None and status in {"completed", "error"}:
        wrong_type = any(
            not isinstance(args.get(key), kind)
            for key, kind in REQUIRED.get(tool, {}).items()
        )
        path = args.get("filePath", args.get("path"))
        if (
            (value is not None and not isinstance(value, dict))
            or wrong_type
            or (tool in PATH_TOOLS and not isinstance(path, str))
        ):
            malformed = "schema_invalid_args"
    metadata = obj(state.get("metadata"))
    failed = status == "error" or metadata.get("isError") is True
    if tool == "bash" and type(metadata.get("exit")) is int:
        failed |= metadata["exit"] != 0
    match_failure = tool == "edit" and failed and bool(MATCH_ERROR.search(error))
    return tool, args, malformed, failed, match_failure


def samples(values):
    return {
        "recorded": len(values),
        "mean": round(mean(values), 2) if values else None,
        "min": min(values, default=None),
        "max": max(values, default=None),
    }


def audit(rows, models):
    counts = {model: Counter() for model in models}
    malformed_by = defaultdict(Counter)
    errors_by = defaultdict(Counter)
    tokens_by = defaultdict(list)
    timings_by = defaultdict(list)
    seen_parents = set()
    pending_edits = set()
    active_session = None
    for session, key, _, info, read_parts, parent in rows:
        model = f"{info.get('providerID')}/{info.get('modelID')}"
        if session != active_session:
            seen_parents.clear()
            pending_edits.clear()
            active_session = session
        parent_id = info.get("parentID")
        first = parent_id not in seen_parents
        seen_parents.add(parent_id)
        if model not in counts:
            continue
        tally = counts[model]
        tally["turns"] += 1
        parts = read_parts(key)
        calls = [part for part in parts if part.get("type") == "tool"]
        visible = [
            part.get("text", "")
            for part in parts
            if part.get("type") == "text"
            and isinstance(part.get("text"), str)
            and not part.get("synthetic")
        ]
        leaks = sum(len(THINK.findall(chunk)) for chunk in visible)
        tally["think_leak_turns"] += bool(leaks)
        tally["think_tags"] += leaks
        usage = [
            obj(part.get("tokens")).get("output")
            for part in parts
            if part.get("type") == "step-finish"
        ]
        usage = usage or [obj(info.get("tokens")).get("output")]
        if all(type(value) is int and value >= 0 for value in usage):
            tokens_by[model].append(sum(usage))
        timing = obj(info.get("time"))
        ttft = timing.get("ttftMs", info.get("ttftMs"))
        if ttft is None and all(
            type(timing.get(field)) is int for field in ("requestStart", "firstToken")
        ):
            ttft = timing["firstToken"] - timing["requestStart"]
        if type(ttft) in (int, float) and 0 <= ttft < float("inf"):
            timings_by[model].append(ttft)
        if first and parent.get("role") == "user":
            choice = parent.get("toolChoice")
            action = any(
                ACTION.match(text.lstrip())
                for part in read_parts(parent_id)
                if part.get("type") == "text"
                and not part.get("synthetic")
                and isinstance(text := part.get("text"), str)
            )
            expected = choice == "required" or obj(choice).get("type") == "tool"
            if expected or (choice != "none" and action):
                tally["tool_expected_turns"] += 1
                tally["expected_no_tool_turns"] += not calls
        for part in parts:
            if part.get("type") == "tool":
                break
            if (
                part.get("type") == "text"
                and not part.get("synthetic")
                and obj(part).get("text")
            ):
                tally["preamble_before_tool_turns"] += bool(calls)
                break
        for call in calls:
            tally["tool_calls"] += 1
            tool, args, malformed, failed, match_failure = tool_details(call)
            if malformed:
                tally["malformed_tool_calls"] += 1
                malformed_by[model][malformed] += 1
            if failed:
                tally["tool_errors"] += 1
                errors_by[model][
                    "unknown" if malformed == "unknown_tool" else tool
                ] += 1
            tally["malformed_or_failed_tool_calls"] += bool(malformed or failed)
            if tool == "edit":
                tally["edit_calls"] += 1
                path = args.get("filePath", args.get("path"))
                target = (
                    (model, parent_id, path) if isinstance(path, str) and path else None
                )
                if target is not None and target in pending_edits:
                    tally["edit_retries"] += 1
                    pending_edits.remove(target)
                if match_failure:
                    tally["edit_string_match_failures"] += 1
                    if target is not None:
                        pending_edits.add(target)

    results = {}
    for model, tally in counts.items():
        calls = tally["tool_calls"]
        edits = tally["edit_calls"]
        failures = tally["malformed_or_failed_tool_calls"]
        retries = tally["edit_retries"]
        results[model] = {
            **{
                metric: tally[metric]
                for metric in (
                    "turns",
                    "tool_calls",
                    "malformed_tool_calls",
                    "tool_errors",
                    "malformed_or_failed_tool_calls",
                    "edit_calls",
                    "edit_string_match_failures",
                    "edit_retries",
                    "tool_expected_turns",
                    "expected_no_tool_turns",
                    "preamble_before_tool_turns",
                    "think_leak_turns",
                    "think_tags",
                )
            },
            "malformed_by_category": dict(sorted(malformed_by[model].items())),
            "tool_errors_by_tool": dict(sorted(errors_by[model].items())),
            "malformed_or_failed_rate": failures / calls if calls else None,
            "edit_retry_rate": retries / edits if edits else None,
            "output_tokens_per_turn": samples(tokens_by[model]),
            "ttft_ms": samples(timings_by[model]),
            "verdict": "LoRA warranted"
            if (
                (calls and failures * 100 >= calls * 5)
                or (edits and retries * 100 >= edits * 10)
            )
            else "not warranted",
        }
    return results


def markdown(results):
    rows = [
        (
            "| Model | Turns | Calls | Malformed | Tool errors | Malformed or failed | "
            "Edit match errors | Edit retries | Missing expected calls | Preambles | "
            "Mean output tokens | Think leak turns | Mean TTFT (ms) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, item in results.items():
        failure_rate = item["malformed_or_failed_rate"]
        retry_rate = item["edit_retry_rate"]
        failure = "—" if failure_rate is None else f"{failure_rate:.1%}"
        retry = "—" if retry_rate is None else f"{retry_rate:.1%}"
        tokens = item["output_tokens_per_turn"]["mean"]
        ttft = item["ttft_ms"]["mean"]
        values = (
            model,
            item["turns"],
            item["tool_calls"],
            item["malformed_tool_calls"],
            item["tool_errors"],
            failure,
            item["edit_string_match_failures"],
            f"{item['edit_retries']} ({retry})",
            f"{item['expected_no_tool_turns']}/{item['tool_expected_turns']}",
            item["preamble_before_tool_turns"],
            tokens,
            item["think_leak_turns"],
            ttft,
        )
        rows.append(
            "| " + " | ".join("—" if x is None else str(x) for x in values) + " |"
        )
    rows.append("")
    warranted = any(item["verdict"] == "LoRA warranted" for item in results.values())
    verdict = "LoRA warranted" if warranted else "not warranted"
    details = ", ".join(
        f"{model} — {item['verdict']}" for model, item in results.items()
    )
    rows.append(f"**Verdict** — {verdict} ({details})")
    if any(not item["tool_calls"] for item in results.values()):
        rows.append("A model with zero observed calls has no call-rate evidence.")
    return "\n".join(rows)


def menu():
    while True:
        print(
            "[1] Run audit (recommended, Enter)\n[2] Show aggregate counts only\n[q] Quit",
            file=sys.stderr,
        )
        try:
            choice = input().strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if choice in {"", "1", "2", "q"}:
            return {"": "audit", "1": "audit", "2": "counts", "q": None}[choice]
        print("Choose 1, 2, or q.", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "A turn is one persisted assistant message. Expected calls use explicit tool choice or "
            "an initial action directive. Edit retries target the same file under the same user "
            "request after a string-match failure. Retry rate divides retries by edit calls. "
            "Missing TTFT is left blank. Session logs are "
            "not mined for timing because they lack a reliable request-to-message join."
        ),
    )
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    parser.add_argument("--data-dir", type=Path, default=data_home / "opencode")
    parser.add_argument(
        "--model", action="append", help="Provider/model ID, repeatable"
    )
    parser.add_argument(
        "--since", type=milliseconds, default=SINCE, help=f"Inclusive (default {SINCE})"
    )
    parser.add_argument(
        "--until", type=milliseconds, help="Exclusive (default no upper bound)"
    )
    parser.add_argument(
        "--format", choices=("both", "json", "markdown"), default="both"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print aggregate counts only"
    )
    parser.add_argument(
        "--interactive", action="store_true", help="Choose audit, counts, or quit"
    )
    args = parser.parse_args(argv)
    models = args.model or MODELS
    if any(not re.fullmatch(r"[\w.:-]+/[\w./:-]+", model) for model in models):
        parser.error("--model requires a provider/model ID")
    if args.until is not None and args.until <= args.since:
        parser.error("--until must be later than --since")
    if args.interactive:
        choice = menu()
        if choice is None:
            return 0
        args.dry_run |= choice == "counts"
    until = args.until if args.until is not None else 2**63 - 1
    database = args.data_dir / "opencode.db"
    try:
        if database.is_file():
            rows = sqlite_rows(database, args.since, until)
        elif (args.data_dir / "storage/message").is_dir():
            rows = legacy_rows(args.data_dir / "storage", args.since, until)
        else:
            raise FileNotFoundError
        with closing(rows):
            results = audit(rows, models)
    except FileNotFoundError:
        print(
            "OpenCode storage is missing. Check --data-dir or run --help.",
            file=sys.stderr,
        )
        return 1
    except RuntimeError:
        print(
            "OpenCode storage changed during the snapshot. Retry when it is idle.",
            file=sys.stderr,
        )
        return 1
    except (OSError, sqlite3.Error):
        print(
            "OpenCode storage could not be read. Check its permissions and layout.",
            file=sys.stderr,
        )
        return 1
    if args.dry_run:
        print(
            json.dumps(
                {
                    model: {
                        key: value
                        for key, value in metrics.items()
                        if type(value) is int
                    }
                    for model, metrics in results.items()
                },
                indent=2,
            )
        )
        return 0
    if args.format in {"both", "json"}:
        print(
            json.dumps(
                {
                    "since_epoch_ms": args.since,
                    "until_epoch_ms": args.until,
                    "models": results,
                },
                indent=2,
            )
        )
    if args.format in {"both", "markdown"}:
        if args.format == "both":
            print()
        print(markdown(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
