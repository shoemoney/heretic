#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'USAGE'
Run on wick in an exclusive oMLX window after the research run releases it.
  Run (default): qwen4/scripts/sweep_mtp_depth.sh --exclusive OUTPUT.jsonl
  Help:          qwen4/scripts/sweep_mtp_depth.sh --help
  Exit:          Leave the command unrun (or press Ctrl-C during a sweep).
Set OPENAI_API_KEY to the main oMLX key if loopback requires authentication.
USAGE
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
if [[ $# != 2 || $1 != --exclusive ]]; then
    usage >&2
    exit 2
fi
if [[ $(uname -s) != Darwin || $(hostname -s) != wick ]]; then
    echo 'Run this on wick during an exclusive oMLX window. See --help.' >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "$HOME/qwen4-tina-trial/venv/bin/python" -B - "$script_dir" "$2" <<'PY'
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import httpx

sys.path.insert(0, sys.argv[1])
from compare_qwen4_builds import SAMPLING, SPEED_PROMPTS, WEATHER_TOOL, measure_speed

ROOT = "http://127.0.0.1:8766"
SETTINGS = "/admin/api/models/Tina/settings"
LOG = Path.home() / ".omlx/logs/server.log"
SUMMARY = re.compile(
    r"omlx\.patches\.mlx_lm_mtp\.batch_generator.*?MTP\[\d+\] finish="
    r".*? accept=(\d+)/(\d+) \((\d+(?:\.\d+)?%|n/a)\)"
)


def pressure_level():
    return int(subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
        text=True, timeout=2,
    ).strip())


def guard_pressure(_signum=None, _frame=None):
    level = pressure_level()
    if level != 1:
        raise RuntimeError(f"Memory pressure level {level}; stopping the sweep.")


def interrupted(signum, _frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


def checked(response):
    response.raise_for_status()
    return response.json()


def tina(admin):
    return next(
        model for model in checked(admin.get("/admin/api/models"))["models"]
        if model["id"] == "Tina"
    )


def set_depth(admin, depth):
    result = checked(admin.put(SETTINGS, json={"mtp_fixed_depth": depth}))
    if not result["success"] or result["settings"].get("mtp_fixed_depth") != depth:
        raise RuntimeError(f"oMLX did not save depth {depth!r}.")
    return result


def change_depth(admin, depth):
    stop = None

    def defer_stop(signum, frame):
        nonlocal stop
        try:
            if signum == signal.SIGALRM:
                guard_pressure()
            else:
                interrupted(signum, frame)
        except (Exception, KeyboardInterrupt) as error:
            stop = error

    # A PUT may still be applying on the server if the client disconnects.
    # Finish the reload response before attempting rollback.
    signals = (signal.SIGALRM, signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    previous = {sig: signal.signal(sig, defer_stop) for sig in signals}
    signal.setitimer(signal.ITIMER_REAL, 1, 1)
    try:
        result = set_depth(admin, depth)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if stop is not None:
        raise stop
    guard_pressure()
    return result


def measure_prompt(client, name, messages, depth):
    payload = {**SAMPLING, "model": "Tina", "messages": messages, "max_tokens": 384}
    if name == "json_tool_call":
        payload.update(tools=[WEATHER_TOOL], tool_choice="required")
    with LOG.open("rb") as log:
        log.seek(0, os.SEEK_END)
        start = log.tell()
        guard_pressure()
        signal.setitimer(signal.ITIMER_REAL, 1, 1)
        try:
            speed = measure_speed(client, payload)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        guard_pressure()
        opened = os.fstat(log.fileno())
        current = LOG.stat()
        if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino) or current.st_size < start:
            raise RuntimeError("oMLX log rotated or was truncated during the prompt.")
        matches = SUMMARY.findall(log.read().decode("utf-8", errors="replace"))
    if len(matches) != 1:
        raise RuntimeError(f"{name}: expected one Lightning MTP summary, found {len(matches)}.")
    accepted, drafted, rate = matches[0]
    return {
        "model": "Tina",
        "depth": depth,
        "prompt": name,
        **speed,
        "accepted_draft_tokens": int(accepted),
        "drafted_tokens": int(drafted),
        "acceptance_percent": None if rate == "n/a" else float(rate[:-1]),
    }


def sweep(admin, client, output):
    guard_pressure()
    model = tina(admin)
    settings = model["settings"]
    if not model["loaded"] or not model["pinned"] or not settings["mtp_enabled"]:
        raise RuntimeError("Tina must be loaded and pinned with Lightning MTP enabled.")
    if settings.get("active_profile_name"):
        raise RuntimeError("Tina has an active settings profile. A depth edit could detach it.")
    original = settings.get("mtp_fixed_depth")
    with LOG.open("rb"), output.open("x", encoding="utf-8") as report:
        changed = False
        try:
            for depth in range(1, 7):
                guard_pressure()
                current = tina(admin)
                if not current["loaded"] or current["is_loading"]:
                    raise RuntimeError("Tina is not ready for a depth change.")
                if current["settings"].get("mtp_fixed_depth") != depth:
                    changed = True
                    result = change_depth(admin, depth)
                    if not result["auto_reloaded"]:
                        raise RuntimeError(f"Tina did not reload at depth {depth}.")
                guard_pressure()
                print(f"Measuring fixed MTP depth {depth}", file=sys.stderr)
                for name, messages in SPEED_PROMPTS.items():
                    row = measure_prompt(client, name, messages, depth)
                    print(json.dumps(row), file=report, flush=True)
        finally:
            if changed:
                # Let rollback finish even if the operator presses Ctrl-C again.
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    signal.signal(sig, signal.SIG_IGN)
                try:
                    restored = set_depth(admin, original)
                    if restored["requires_reload"] and not restored["auto_reloaded"]:
                        raise RuntimeError("The original setting was saved but Tina did not reload immediately.")
                    if not tina(admin)["loaded"]:
                        raise RuntimeError("The original setting was saved but Tina is unloaded.")
                    print(f"Restored Tina's fixed depth to {json.dumps(original)}.", file=sys.stderr)
                except Exception:
                    print(
                        "Check Tina in oMLX Admin and restore its fixed depth to "
                        f"{json.dumps(original)}. Any completed rows are in {output}.",
                        file=sys.stderr,
                    )
                    raise


def main():
    signal.signal(signal.SIGALRM, guard_pressure)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    key = os.getenv("OPENAI_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    output = Path(sys.argv[2])
    with (LOG.parent.parent / "tina-mtp-depth-sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (
            httpx.Client(base_url=ROOT, headers=headers, timeout=300, trust_env=False) as admin,
            httpx.Client(base_url=f"{ROOT}/v1/", headers=headers, timeout=120, trust_env=False) as client,
        ):
            sweep(admin, client, output)
    print(f"Completed all six depths. Open {output} for per-prompt results.")


try:
    main()
except (Exception, KeyboardInterrupt) as error:
    sys.exit(f"Sweep stopped: {error}\nCheck the reported condition before retrying. See --help for options.")
PY
