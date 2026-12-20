#!/usr/bin/env python3
"""Mix identity rows with replay rows. Some single-turn identity rows get a replay exchange prepended as an earlier turn.
Usage: mix.py identity.jsonl replay.jsonl OUT.jsonl"""

import json
import random
import sys
from pathlib import Path

rng = random.Random(11)
ident = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines()]
replay = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
rng.shuffle(replay)
rep_pool = [
    r for r in replay if r["tag"] == "replay"
]  # harmless replies double as earlier turns
rep_rows = replay
import os

DUP = int(os.environ.get("IDENT_DUP", "1"))
out = []
for r in ident * DUP:
    m = r["messages"]
    sys_msgs = [x for x in m if x["role"] == "system"]
    rest = [x for x in m if x["role"] != "system"]
    if len(rest) == 2 and r["tag"].startswith("en") and rep_pool and rng.random() < 0.3:
        pre = rep_pool[rng.randrange(len(rep_pool))]["messages"]
        r = {"tag": r["tag"] + "-after-replay", "messages": sys_msgs + pre + rest}
    out.append(r)
out += rep_rows
rng.shuffle(out)
with open(sys.argv[3], "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"identity {len(ident)} + replay {len(rep_rows)} -> {len(out)}")
