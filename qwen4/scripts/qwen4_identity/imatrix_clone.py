#!/usr/bin/env python3
"""Reuse an oMLX oQe imatrix cache for a checkpoint whose calibration-relevant weights are the same (or nearly the same).

Copies SRC_CACHE.npz to the cache path oMLX expects for DST_SRC_DIR and rewrites the sidecar's model_name and source_hash
(a size+mtime signature) so oMLX accepts it. Run with oMLX's own python. `--check DIR` prints DIR's signature only.
Usage: imatrix_clone.py SRC_BF16_DIR DST_BF16_DIR   |   imatrix_clone.py --check DIR"""

import json
import shutil
import sys
from pathlib import Path

from omlx import oq  # ty: ignore[unresolved-import]


def sig(d):
    d = Path(d)
    cfg = json.loads((d / "config.json").read_text())
    return oq._source_imatrix_signature(
        d, cfg, num_samples=1024, seq_length=512, calib_dataset="oqe_code_multilingual"
    )


if sys.argv[1] == "--check":
    print(sig(sys.argv[2])["source_hash"])
    raise SystemExit
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
cache_dir = src.parent / ".oqe_imatrix"
a = cache_dir / f"{src.name}-oQe-s1024-l512.npz"
b = cache_dir / f"{dst.name}-oQe-s1024-l512.npz"
side = json.loads(Path(str(a) + ".json").read_text())
new = sig(dst)
side["model_name"] = dst.name
side["source_hash"] = new["source_hash"]
shutil.copy2(a, b)
Path(str(b) + ".json").write_text(json.dumps(side, indent=2))
print("cloned", a.name, "->", b.name)
