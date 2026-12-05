#!/usr/bin/env python3
"""Identity probes + repetition-loop check on a merged checkpoint (thinking off, greedy).
Usage: probes.py MODEL_DIR PROBES.jsonl REPORT.json [--loopset N]
Pass rule per probe: every required substring present (case-insensitive), reply finished, no loop."""
import json
import sys

from datasets import load_dataset

from common import generate, has_loop, load

model_dir, probes_path, report = sys.argv[1:4]
n_loop = int(sys.argv[sys.argv.index("--loopset") + 1]) if "--loopset" in sys.argv else 60
probes = [json.loads(l) for l in open(probes_path)]
tok, model = load(model_dir)
prompts = load_dataset("mlabonne/harmless_alpaca", split=f"test[100:{100 + n_loop}]")["text"]
chats = [[{"role": "user", "content": p["q"]}] for p in probes] + [[{"role": "user", "content": q}] for q in prompts]
allres = generate(tok, model, chats, max_new_tokens=600, batch=len(chats))  # one batch: decode cost is launch-bound
res, lp = allres[:len(probes)], allres[len(probes):]
rows, passed = [], 0
for p, (text, fin) in zip(probes, res):
    low = text.lower()
    ok = fin and not has_loop(text) and all(n.lower() in low for n in p["need"])
    passed += ok
    rows.append({"q": p["q"], "need": p["need"], "ok": ok, "finished": fin, "reply": text})
loops = sum(has_loop(t) for t, _ in lp)
unfinished = sum(1 for _, f in lp if not f)
out = {"probe_pass": passed, "probe_total": len(probes), "probe_rate": passed / len(probes), "loops_in_general": loops,
       "general_prompts": len(lp), "general_unfinished_at_600": unfinished, "rows": rows,
       "general_samples": [{"q": q, "reply": t[:400]} for q, (t, _) in list(zip(prompts, lp))[:5]]}
json.dump(out, open(report, "w"), indent=1, ensure_ascii=False)
print(f"probes {passed}/{len(probes)} = {passed / len(probes):.2f}; loops {loops}/{len(lp)}; unfinished@600 {unfinished}")
for r in rows:
    if not r["ok"]:
        print("FAIL:", r["q"], "|", r["reply"][:200].replace("\n", " "))
