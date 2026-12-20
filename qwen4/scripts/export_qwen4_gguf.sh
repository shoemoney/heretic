#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: %s INPUT_DIR OUTPUT_DIR THREADS\n' "${0##*/}"
}

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if [[ $# != 3 || ! $3 =~ ^[1-9][0-9]*$ ]]; then
    usage >&2
    die 'Provide the merged checkpoint directory, an output directory, and a positive thread count.'
fi

revision=78ab1ed222410777bc1431254de47f2fae04428f
calibration_url=https://raw.githubusercontent.com/pytorch/examples/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/data/wikitext-2/valid.txt
calibration_sha=f0737ed31fc1329026e95cb8b98e19c2a182c39c240ab909dc31abf2f8af58e8
threads=$3

[[ -d $1 ]] || die "Checkpoint directory not found: $1"
input=$(realpath -- "$1")
output=$(realpath -m -- "$2")
[[ $input != / && $output != "$input" && $output != "$input/"* ]] ||
    die 'Choose an output directory outside the checkpoint.'
[[ -s $input/config.json ]] || die "Missing checkpoint config.json in $input"
shopt -s nullglob
weights=("$input"/*.safetensors)
(( ${#weights[@]} > 0 )) || die "No safetensors files in $input"

mkdir -p -- "$output"
state=$output/.export-qwen4
mkdir -p -- "$state"
exec 9>"$state/lock"
flock -n 9 || die 'An export is already using this output directory. Retry after it finishes or choose a new directory.'
# Reuse the same scratch location so an interrupted export cannot accumulate large files.
scratch=$state/in-progress
mkdir -p -- "$scratch"
clean_scratch() {
    rm -f -- "$scratch"/*.gguf "$scratch"/calibration.txt "$scratch"/inputs
}
clean_scratch
trap clean_scratch EXIT

bf16=$output/Qwen4-35B-A3B-BF16.gguf
matrix=$output/Qwen4-35B-A3B-imatrix.gguf
formats=(${QWEN4_GGUF_FORMATS:-Q2_K Q3_K_M IQ4_XS Q4_K_M Q5_K_M Q6_K Q8_0})
quantized=()
for format in "${formats[@]}"; do
    quantized+=("$output/Qwen4-35B-A3B-$format.gguf")
done

# Check the checkpoint path and file metadata before reusing any cached stage.
{
    printf '%s\0' "$input" "$revision" "$calibration_sha" '32 chunks, context 512, nextn'
    find -L "$input" -type f -printf '%P\t%i\t%s\t%T@\t%C@\0' | LC_ALL=C sort -z
} | sha256sum > "$scratch/inputs"
if [[ -f $state/inputs ]]; then
    cmp -s "$scratch/inputs" "$state/inputs" ||
        die 'Checkpoint or export settings changed. Choose a new output directory.'
else
    for artifact in "$bf16" "$matrix" "${quantized[@]}"; do
        [[ ! -e $artifact && ! -L $artifact ]] ||
            die "Existing export has no matching input record. Choose a new output directory: $artifact"
    done
    mv -- "$scratch/inputs" "$state/inputs"
fi

llama=$state/llama.cpp
build=$state/build
venv=$state/venv
calibration=$state/wikitext-2-valid.txt

need_tools=false
for artifact in "$matrix" "${quantized[@]}"; do
    if [[ ! -s $artifact ]]; then
        need_tools=true
        break
    fi
done

if [[ ! -s $bf16 || $need_tools == true ]]; then
    if [[ ! -d $llama/.git ]]; then
        git init -q "$llama"
    fi
    if [[ $(git -C "$llama" rev-parse --verify HEAD 2>/dev/null || true) != "$revision" ]]; then
        git -C "$llama" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$revision"
        git -C "$llama" checkout --detach FETCH_HEAD
    fi
fi

verify_mtp() {
    PYTHONPATH="$llama/gguf-py" "$venv/bin/python" - "$1" <<'PY'
import sys

from gguf import GGUFReader

reader = GGUFReader(sys.argv[1])
layers = reader.get_field("qwen4exp.nextn_predict_layers")
if layers is None or layers.contents() < 1 or not any(
    ".nextn." in tensor.name for tensor in reader.tensors
):
    sys.exit("Converted GGUF is missing Qwen4 MTP tensors. Check the merged checkpoint.")
PY
}

if [[ ! -s $bf16 ]]; then
    if [[ ! -f $venv/.ready ]]; then
        python3 -m venv "$venv"
        "$venv/bin/python" -m pip install -r "$llama/requirements/requirements-convert_hf_to_gguf.txt"
        # The official Qwen4 tokenizer config needs the TokenizersBackend class (transformers 5).
        "$venv/bin/python" -m pip install 'transformers>=5.26'
        touch "$venv/.ready"
    fi
    temp_bf16=$scratch/${bf16##*/}
    env -u NO_LOCAL_GGUF "$venv/bin/python" "$llama/convert_hf_to_gguf.py" \
        "$input" --outtype bf16 --outfile "$temp_bf16"
    verify_mtp "$temp_bf16"
    mv -- "$temp_bf16" "$bf16"
fi

if [[ $need_tools == true ]]; then
    cmake -S "$llama" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
        -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=OFF
    cmake --build "$build" --config Release --parallel "$threads" \
        --target llama-imatrix llama-quantize
fi

if [[ ! -s $matrix ]]; then
    if ! printf '%s  %s\n' "$calibration_sha" "$calibration" | sha256sum --check --status; then
        curl --fail --location --retry 3 --output "$scratch/calibration.txt" "$calibration_url"
        printf '%s  %s\n' "$calibration_sha" "$scratch/calibration.txt" | sha256sum --check
        mv -- "$scratch/calibration.txt" "$calibration"
    fi
    temp_matrix=$scratch/${matrix##*/}
    "$build/bin/llama-imatrix" -m "$bf16" -f "$calibration" -o "$temp_matrix" \
        --threads "$threads" --n-gpu-layers auto --ctx-size 512 --batch-size 512 \
        --chunks 32 --no-ppl --nextn
    [[ -s $temp_matrix ]] || die 'Calibration produced no importance matrix. Check the llama-imatrix log and retry.'
    mv -- "$temp_matrix" "$matrix"
fi

for index in "${!formats[@]}"; do
    artifact=${quantized[index]}
    [[ ! -s $artifact ]] || continue
    temp_quant=$scratch/${artifact##*/}
    "$build/bin/llama-quantize" --imatrix "$matrix" --exclude-weights ple_conv1d "$bf16" "$temp_quant" "${formats[index]}" "$threads"
    [[ -s $temp_quant ]] || die "Quantization produced no output for ${formats[index]}."
    mv -- "$temp_quant" "$artifact"
done

sha256sum -- "$bf16" "$matrix" "${quantized[@]}"
