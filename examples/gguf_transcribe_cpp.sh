#!/usr/bin/env bash
# Zero-Python GGUF transcription with transcribe.cpp v0.6.0+ (Cohere Transcribe 2).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/.cache/transcribe-gguf}"
SRC_DIR="$WORK_DIR/transcribe.cpp"
BUILD_DIR="$WORK_DIR/build"
MODEL_DIR="$WORK_DIR/models"
mkdir -p "$WORK_DIR" "$MODEL_DIR"

# 1. Build transcribe.cpp (CPU on Linux/Windows, Metal automatically on Apple Silicon).
if [ ! -d "$SRC_DIR/.git" ]; then
  git clone --depth 1 --branch v0.6.0 https://github.com/handy-computer/transcribe.cpp.git "$SRC_DIR"
fi
cmake -S "$SRC_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
# For NVIDIA GPUs, configure with CUDA instead of the line above:
# cmake -S "$SRC_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DTRANSCRIBE_CUDA=ON
cmake --build "$BUILD_DIR" -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
CLI="$BUILD_DIR/bin/transcribe-cli"

# 2. Download a recommended preset (swap to the Pico preset if preferred).
REPO="hKomi/hkomi-transcribe-nano-ja-GGUF"
GGUF_FILE="hkomi-transcribe-nano-ja-Q8_0.gguf"
if [ ! -s "$MODEL_DIR/$GGUF_FILE" ]; then
  if command -v hf >/dev/null 2>&1; then
    hf download "$REPO" "$GGUF_FILE" --local-dir "$MODEL_DIR"
  else
    (cd "$MODEL_DIR" && curl -fL "https://huggingface.co/${REPO}/resolve/main/${GGUF_FILE}" -o "${GGUF_FILE}")
  fi
fi
# Pico preset:
# REPO="hKomi/hkomi-transcribe-pico-ja-GGUF"
# GGUF_FILE="hkomi-transcribe-pico-ja-Q6_K.gguf"

# 3. Single-file transcription with native word timestamps.
"$CLI" \
  -m "$MODEL_DIR/$GGUF_FILE" \
  -l ja --style verbatim --timestamps word \
  "$REPO_ROOT/samples/sample_ja.wav"

# 4. Batched GPU throughput run with JSONL output (segment-level; use single-file
# mode above for native word timestamps). Use a CUDA build (-DTRANSCRIBE_CUDA=ON)
# with --backend cuda for GPU runs; auto selects Metal/CPU on the default build.
printf '%s\n' "$REPO_ROOT/samples/sample_ja.wav" > "$WORK_DIR/batch.list"
"$CLI" \
  -m "$MODEL_DIR/$GGUF_FILE" \
  -l ja --style verbatim --timestamps none \
  --batch "$WORK_DIR/batch.list" --batch-size 16 --batch-jsonl \
  > "$WORK_DIR/batch.jsonl"
