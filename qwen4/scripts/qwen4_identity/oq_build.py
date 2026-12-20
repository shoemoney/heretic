#!/usr/bin/env python3
"""Build one oQ level with oMLX's streaming quantizer (never mlx-lm convert: it drops block_inject_weight tensors).
Run with oMLX's own python on the Mac that holds the BF16 checkpoint.

Usage: oq_build.py SRC_BF16 DST LEVEL [--ngram-bits 8]
LEVEL is 3, 4, 6 or 8. oMLX keeps the N-gram table at max(level, 4) bits, group 32. `--ngram-bits 8` is a
variant for a 4-bit core with an 8-bit N-gram table: oMLX has no option for it, so the table-bits helper is
overridden for this one build."""

import sys

from mlx_lm.tokenizer_utils import load as L  # ty: ignore[unresolved-import]
from omlx import oq  # ty: ignore[unresolved-import]

src, dst, level = sys.argv[1], sys.argv[2], int(sys.argv[3])
if "--ngram-bits" in sys.argv:
    bits = int(sys.argv[sys.argv.index("--ngram-bits") + 1])
    oq._offload_table_bits = lambda lvl, _b=bits: _b
oq.load_mlx_lm_tokenizer = lambda p, *a, **k: L(
    p, tokenizer_config_extra={"trust_remote_code": True}
)


def prog(msg, frac):
    print(f"{frac:.3f} {msg}", flush=True)


oq.quantize_oq_streaming(
    src,
    dst,
    level,
    group_size=64,
    progress_callback=prog,
    preserve_mtp=True,
    trust_remote_code=True,
    enhanced=True,
    imatrix_num_samples=1024,
    imatrix_seq_length=512,
)
print("DONE", flush=True)
