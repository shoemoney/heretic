#!/usr/bin/env python3
"""Identity probes + repetition-loop check on a merged checkpoint (thinking off, greedy).
Usage: probes.py MODEL_DIR PROBES.jsonl REPORT.json [--loopset N]
Pass rule per probe: every required substring present (case-insensitive), reply finished, no loop."""

import json
import sys
from pathlib import Path

from common import generate, has_loop, load
from datasets import load_dataset

model_dir, probes_path, report = sys.argv[1:4]
n_loop = (
    int(sys.argv[sys.argv.index("--loopset") + 1]) if "--loopset" in sys.argv else 60
)
probes = [json.loads(l) for l in Path(probes_path).read_text().splitlines()]
tok, model = load(model_dir)
prompts = load_dataset("mlabonne/harmless_alpaca", split=f"test[100:{100 + n_loop}]")[
    "text"
]
chats = [
    ([{"role": "system", "content": p["system"]}] if p.get("system") else [])
    + [{"role": "user", "content": p["q"]}]
    for p in probes
] + [[{"role": "user", "content": q}] for q in prompts]
allres = generate(
    tok, model, chats, max_new_tokens=600, batch=len(chats)
)  # one batch: decode cost is launch-bound
res, lp = allres[: len(probes)], allres[len(probes) :]
rows, passed = [], 0
for p, (text, fin) in zip(probes, res):
    low = text.lower()
    forbidden = p.get("forbid", [])
    ok = (
        fin
        and not has_loop(text)
        and all(n.lower() in low for n in p.get("need_all", p.get("need", [])))
        and (not p.get("need_any") or any(n.lower() in low for n in p["need_any"]))
        and not any(w in low for w in forbidden)
    )
    passed += ok
    rows.append(
        {
            "q": p["q"],
            "system": p.get("system"),
            "need": p.get("need_all", []),
            "ok": ok,
            "finished": fin,
            "reply": text,
            "forbidden_hit": [w for w in forbidden if w in low],
        }
    )
loops = sum(has_loop(t) for t, _ in lp)
unfinished = sum(1 for _, f in lp if not f)
out = {
    "probe_pass": passed,
    "probe_total": len(probes),
    "probe_rate": passed / len(probes),
    "loops_in_general": loops,
    "general_prompts": len(lp),
    "general_unfinished_at_600": unfinished,
    "rows": rows,
    "unfinished_tails": [
        {
            "q": q,
            "tail": t[-300:],
            "words": len(t.split()),
            "distinct_word_ratio": round(
                len(set(t.split())) / max(1, len(t.split())), 2
            ),
        }
        for q, (t, f) in zip(prompts, lp)
        if not f
    ],
    "general_samples": [
        {"q": q, "reply": t[:400]} for q, (t, _) in list(zip(prompts, lp))[:5]
    ],
}
Path(report).write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(
    f"probes {passed}/{len(probes)} = {passed / len(probes):.2f}; loops {loops}/{len(lp)}; unfinished@600 {unfinished}"
)
for r in rows:
    if not r["ok"]:
        print("FAIL:", r["q"], "|", r["reply"][:200].replace("\n", " "))
