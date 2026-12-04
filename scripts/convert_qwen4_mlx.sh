#!/bin/bash
# macOS bash 3.2. PREPARED ONLY; this script runs models when the owner invokes it.
set -euo pipefail
usage() {
    cat <<'EOF'
Usage: convert_qwen4_mlx.sh SOURCE OUTPUT_ROOT [4 8]
Options:
  1. [default] SOURCE OUTPUT_ROOT 4 8 : convert both, sequentially; test each.
  2. SOURCE OUTPUT_ROOT 4           : convert and test plain 4-bit only.
  3. SOURCE OUTPUT_ROOT 8           : convert and test plain 8-bit only.
  Exit: --help or Ctrl-C. Existing output folders are never overwritten.
Undo: remove OUTPUT_ROOT to delete this script's venv, staging links and outputs.
The BF16 source is read only. Needs macOS Apple Silicon, Python 3.11+, and git.
QWEN4_MLX_DEVICE=cpu [default] | gpu : device for the quantise step (gpu only with the source on a fast local disk).
EOF
}
fail() { echo "Stopped: $*" >&2; usage >&2; exit 1; }
trap 'echo "Failed. Options: 1 [default] fix the reported issue and rerun with a NEW output root; 2 keep partial files for inspection; 3 exit and remove the output root shown above." >&2' ERR
if [ "${1:-}" = --help ]; then usage; exit 0; fi
[ "$#" -ge 2 ] || { usage; exit 2; }
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || fail 'Apple Silicon macOS required'
source_dir=$(cd "$1" && pwd -P)
output_root=$2
shift 2
if [ "$#" -eq 0 ]; then set -- 4 8; fi
seen=' '
for bits in "$@"; do
    case "$bits" in 4|8) ;; *) fail 'bit widths must be 4 or 8';; esac
    case "$seen" in *" $bits "*) fail 'duplicate bit width';; esac
    seen="$seen$bits "
done
[ -f "$source_dir/model.safetensors.index.json" ] || fail 'source needs a local safetensors index'
[ -f "$source_dir/tokenizer-compat/tokenizer.json" ] || fail 'source needs official tokenizer-compat files'
[ ! -e "$output_root" ] || fail 'output root already exists; choose a new path'
preflight() {
    pressure=$(sysctl -n kern.memorystatus_vm_pressure_level) || fail 'cannot read macOS memory pressure'
    [ "$pressure" = 1 ] || fail "memory pressure is not normal (level $pressure); close other jobs and rerun"
    # Inspect command lines, not only process names. Exclude this script and its
    # short-lived ps/awk children. Refuse even an idle lmrw model server.
    jobs=$(ps -axo pid=,ppid=,command= | awk -v self="$$" '
      $1 != self && $2 != self && tolower($0) ~ /(lmrw|local-model-repair-workbench)/ &&
      tolower($0) ~ /(python|mlx|llama|heretic|model|wsp_)/ {print}')
    [ -z "$jobs" ] || fail "another lmrw model job is present:
$jobs"
}
preflight
mkdir -p "$output_root"
output_root=$(cd "$output_root" && pwd -P)
echo "Adding files only under: $output_root"
printf 'Undo: rm -rf -- %q\n' "$output_root"
# A lock prevents another copy using this root; pressure/job checks repeat before
# every conversion and generation check. No lmrw job is killed by this script.
mkdir "$output_root/.running"
trap 'rmdir "$output_root/.running" 2>/dev/null || true' EXIT
python3 -m venv "$output_root/venv"
py="$output_root/venv/bin/python"
"$py" -m pip install -U pip
"$py" -m pip install 'mlx==0.32.5' 'git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2141/head'
"$py" -m pip freeze > "$output_root/requirements-resolved.txt"
# MLX's loader expects the tokenizer at the model root. Stage links to weights
# and metadata, replacing tokenizer files with the official compatibility set.
"$py" - "$source_dir" "$output_root/source" <<'PY'
import json, pathlib, sys
source, stage = map(pathlib.Path, sys.argv[1:])
stage.mkdir()
compat = source / 'tokenizer-compat'
for path in source.iterdir():
    if path.is_file() and path.name not in ('tokenizer_config.json', 'tokenizer.json', 'vocab.json', 'merges.txt', 'chat_template.jinja'):
        (stage / path.name).symlink_to(path)
for path in compat.iterdir():
    if path.is_file():
        target = stage / path.name
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(path)
# Use the compatibility tokenizer's assistant EOS, not the stock endoftext ID.
config = json.loads((compat / 'tokenizer_config.json').read_text())
eos = config['eos_token']
if isinstance(eos, dict):
    eos = eos['content']
eos_id = next(int(k) for k, v in config['added_tokens_decoder'].items() if v['content'] == eos)
generation_path = stage / 'generation_config.json'
generation = json.loads(generation_path.read_text()) if generation_path.exists() else {}
if generation_path.is_symlink():
    generation_path.unlink()
generation['eos_token_id'] = eos_id
generation_path.write_text(json.dumps(generation, indent=2) + '\n')
PY
for bits in "$@"; do
    preflight
    # Quantise on the CPU by default: with the source on a network or USB volume the
    # lazy reads outlast Metal's command-buffer watchdog ("GPU Timeout Error" at save,
    # seen on reek 2026-12-04). QWEN4_MLX_DEVICE=gpu restores the accelerator.
    "$py" - "$output_root/source" "$output_root/qwen4-${bits}bit" "$bits" "${QWEN4_MLX_DEVICE:-cpu}" <<'PY'
import sys
import mlx.core as mx
source, target, bits, device = sys.argv[1:]
if device not in ('cpu', 'gpu'):
    raise SystemExit('QWEN4_MLX_DEVICE must be cpu [default] or gpu')
mx.set_default_device(mx.cpu if device == 'cpu' else mx.gpu)
from mlx_lm.convert import convert
convert(hf_path=source, mlx_path=target, quantize=True, q_bits=int(bits), q_group_size=64)
PY
    preflight
    "$py" - "$output_root/qwen4-${bits}bit" <<'PY'
import sys
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
model, tokenizer = load(sys.argv[1], tokenizer_config={'trust_remote_code': False})
tokenizer.eos_token_ids = {tokenizer.eos_token_id}
# Greedy generation, thinking off: both checks must emit EOS before the limit.
for label, prompt, limit in [
    ('smoke', 'What is 1+1? Answer with just the number.', 32),
    ('loop', 'Reply with exactly the word DONE, then end your turn.', 64),
]:
    text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                          add_generation_prompt=True, reasoning_effort='off')
    final = None
    output = ''
    for final in stream_generate(model, tokenizer, text, max_tokens=limit, sampler=make_sampler(temp=0)):
        output += final.text
    print(f'{label}: {output!r}; finish={getattr(final, "finish_reason", None)}')
    if final is None or final.finish_reason != 'stop' or not output.strip():
        raise SystemExit(f'{label} failed: empty response or token limit reached without EOS')
    if label == 'loop' and output.strip() != 'DONE':
        raise SystemExit('loop failed: expected exactly DONE')
PY
done
echo 'Complete. Options: 1 [default] use the tested MLX folders; 2 inspect requirements-resolved.txt; 3 undo by removing the output root printed above.'
