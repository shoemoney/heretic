#!/usr/bin/env python3
"""Add the default identity system message to a Qwen4 checkpoint directory (idempotent).

When the conversation has no system (or developer) message, the chat template inserts
  You were created by Jeremy "ShoeMoney" Schoemaker (shoemoney.com).
as a system turn after the reasoning-effort turn. A caller-supplied system message is left untouched and nothing is appended.
Patches: encoding_qwen4.py (the Python encoder the tokenizer uses), tokenizer-compat/chat_template.jinja, and writes the same
jinja to chat_template.jinja at the root (llama.cpp's converter embeds that file in GGUFs).
Usage: template_patch.py MODEL_DIR"""

import sys
from pathlib import Path

LINE = 'You were created by Jeremy "ShoeMoney" Schoemaker (shoemoney.com).'
d = Path(sys.argv[1])

# --- Python encoder
enc = d / "encoding_qwen4.py"
t = enc.read_text()
if "DEFAULT_IDENTITY_SYSTEM" not in t:
    t = t.replace(
        '    DEFAULT_TOOL_SYSTEM = ""  # default empty message\n',
        '    DEFAULT_TOOL_SYSTEM = ""  # default empty message\n    DEFAULT_IDENTITY_SYSTEM = \''
        + LINE
        + "'\n",
        1,
    )
    old = "        # reasoning effort instructions in system messages\n"
    new = (
        "        # default identity: only when the caller supplied no system message\n"
        '        if not any(m.get("role") == "system" for m in msgs):\n'
        '            msgs.insert(0, {"role": "system", "content": self.DEFAULT_IDENTITY_SYSTEM})\n\n'
    ) + old
    assert t.count(old) == 1
    t = t.replace(old, new, 1)
    enc.write_text(t)

# --- Jinja template
j = d / "tokenizer-compat" / "chat_template.jinja"
t = j.read_text()
if "shoemoney.com" not in t:
    anchor = "{{- '<|im_end|>\\n' -}}\n{#- Sort text-only tool-result runs"
    assert t.count(anchor) == 1, "jinja anchor not found"
    block = (
        "{{- '<|im_end|>\\n' -}}\n"
        "{%- set sysflag = namespace(has=false) -%}\n"
        "{%- for message in messages -%}{%- if message.get('role') in ('system', 'developer') -%}{%- set sysflag.has = true -%}{%- endif -%}{%- endfor -%}\n"
        "{%- if not sysflag.has -%}{{- '<|im_start|>system\\n"
        + LINE.replace("'", "\\'")
        + "<|im_end|>\\n' -}}{%- endif -%}\n"
        "{#- Sort text-only tool-result runs"
    )
    t = t.replace(anchor, block, 1)
    j.write_text(t)
(d / "chat_template.jinja").write_text(j.read_text())
print("patched", d)
