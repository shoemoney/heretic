#!/usr/bin/env bash
# Run inside an already provisioned PyTorch pod. Never creates or terminates pods.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
usage() {
    echo "Run on the pod (default): bash $here/run-pilot.sh NEW_RUN_DIR"
    echo "Show help: bash $here/run-pilot.sh --help"
    echo "Cancel: Ctrl+C. The pod stays billable until you terminate it."
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# != 1 || -e $1 ]]; then
    echo "Choose a new directory to keep previous runs intact." >&2
    usage >&2
    exit 2
fi
trap 'echo "Pilot stopped. Inspect the log, retry in a new directory, or terminate the pod to stop billing." >&2' ERR
mkdir -p -- "$1"
cd -- "$1"
exec > >(tee pilot.log) 2>&1
export HF_HOME="$PWD/hf" HERETIC_CONFIG_FILE="$here/pilot.toml" PYTHONUNBUFFERED=1
python - <<'PY'
import shutil
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("A BF16 CUDA device is required. Check the image and PyTorch installation.")
print(torch.cuda.get_device_name(), torch.ones(1, device="cuda").item())
if torch.cuda.mem_get_info()[0] < 70 * 2**30:
    raise SystemExit("Choose a GPU with at least 70 GiB free for this pilot.")
if shutil.disk_usage(".").free < 150 * 2**30:
    raise SystemExit("Choose a workspace with at least 150 GiB free for the base and merged models.")
PY
# Use the project environment's Python, including on images with another global CLI.
python -c 'from heretic.main import run; run()'
python "$here/verify.py" pilot-bf16
echo "Copy pilot-bf16, checkpoints and pilot.log off the pod, then terminate it to stop billing."
