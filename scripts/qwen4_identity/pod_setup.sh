#!/usr/bin/env bash
# One-shot environment for a RunPod PyTorch 2.8 / CUDA 12.8 image (runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04).
# Expects the fork checked out at /workspace/heretic and HF_TOKEN in the environment. Never writes the token to disk.
set -euxo pipefail
pip install -q -U "huggingface_hub[cli]>=1.0" hf_xet "jinja2>=3.1.6"
# heretic pins huggingface-hub~=1.33 while transformers 5.26 needs >=2.4: install the stack first, the fork without deps.
pip install -q "transformers[kernels]~=5.26.0" "accelerate~=1.15" "peft~=0.21" datasets immutabledict langdetect "optuna~=5.0" \
    psutil py-cpuinfo "pydantic-settings~=2.15" "questionary~=2.1" "rich~=15.0" "tomli-w~=1.2" tqdm "numpy~=2.2" ipython bitsandbytes
pip install -q --no-deps -e /workspace/heretic
pip install -q --no-deps lm-eval
pip install -q -U "jinja2>=3.1.6"
python3 -c "import heretic.main"
echo SETUP_DONE
