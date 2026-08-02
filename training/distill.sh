#!/usr/bin/env bash
# Train the student, convert it to GGUF, and register it with Ollama.
#
# Run after `./gradlew bootRun --args='distill'` has written data/train.jsonl, and before
# `./gradlew bootRun --args='evaluate'` scores the result.
set -euo pipefail
cd "$(dirname "$0")"

LLAMA_CPP_DIR=llama.cpp
MERGED_DIR=out/merged
GGUF_FILE=out/student-q8_0.gguf
MODEL_NAME=fraud-triage-student

echo "==> installing the training environment (CPU torch)"
uv sync

echo "==> LoRA fine-tuning the student"
uv run python train_lora.py

if [ ! -d "$LLAMA_CPP_DIR" ]; then
    echo "==> fetching llama.cpp for its GGUF converter"
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
fi

# q8_0 straight out of the converter, so building llama.cpp's C++ quantizer is not
# needed. The teacher is served at q4, so the student is still carrying the heavier
# numeric format of the two — any speed win measured here is a floor, not a ceiling.
echo "==> converting the merged model to GGUF (q8_0)"
uv run python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$MERGED_DIR" \
    --outfile "$GGUF_FILE" --outtype q8_0

echo "==> registering '$MODEL_NAME' with Ollama"
ollama create "$MODEL_NAME" -f Modelfile

echo
echo "student registered. next: ../gradlew bootRun --args='evaluate'"
