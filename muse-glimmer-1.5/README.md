# Muse Glimmer 1.5 30B on RunPod

This three-trial pilot uses the [original BF16 model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa).
Heretic edits the language model and saves the complete multimodal checkpoint.
The 32 prompts per training split and 16 per evaluation split are for testing
the pipeline. Evaluate quality separately before using the result.

## Check a downloaded checkpoint

From the repository root in the project environment, run
`python muse-glimmer-1.5/verify.py /path/to/Muse-Glimmer-1.5-30B`.
This compares tensor names, shapes and dtypes to a model built on the meta
device and checks the processor, stop IDs and direct reply format. It reads
headers only. Verify the shard hashes separately to check the payload.

## Start the pilot on an existing pod

Use a single H200 with 250 GB of workspace storage and a Python 3.11+
PyTorch image with matching CUDA torch and torchvision. Copy this checkout
to `/workspace/heretic`. The commands below preserve the image's CUDA
packages and avoid the repository's CPU wheel index.

```bash
cd /workspace/heretic
python -m venv --system-site-packages /workspace/muse-env
source /workspace/muse-env/bin/activate
python -m pip install -e . 'transformers[kernels]==5.26.0'
bash muse-glimmer-1.5/run-pilot.sh /workspace/muse-pilot-01
```

The default run downloads the pinned revision to the new run directory.
To reuse a verified checkpoint on the pod, set `HERETIC_MODEL` to its
absolute directory before running the script. Keep the source outside the
run directory. The two pinned evaluation datasets need Hub access.

The template ends its generation prompt at `<|start|>assistant`. The pilot
appends ` to=user<|message|>` for both baseline and edited replies, matching
the template's direct assistant message. This measures answers conditioned
on that header. It does not test the model's choice of recipient or reasoning
length. The exported template stays unchanged.

## Finish or stop

- **Save results (default).** Copy `pilot-bf16/`, `checkpoints/` and
  `pilot.log` to durable storage. Check the copied model before terminating
  the pod.
- **Retry.** Inspect `pilot.log`, correct the failure and choose a new run
  directory. Existing directories are never reused.
- **Cancel.** Press Ctrl+C. Terminate the pod in RunPod when finished.
  Exiting the script alone does not stop billing.
