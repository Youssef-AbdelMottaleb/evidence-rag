#!/usr/bin/env bash
# Register the judge model with Ollama from a pinned GGUF file.
#
# Why not `ollama pull gemma3:4b`? The Ollama registry refuses downloads from Ollama 0.17.x
# ("requires a newer version of Ollama"), and upgrading needs root. Importing the same model
# from a pinned Hugging Face file works on 0.17 and is more reproducible: the exact weights
# are fixed by revision and SHA-256 below.
#
#   bash scripts/setup_judge_model.sh
set -euo pipefail
cd "$(dirname "$0")/.."

REPO="unsloth/gemma-3-4b-it-GGUF"
REV="5a3566e716d80f709ed7b79817eaf7733d2a1fce"
FILE="gemma-3-4b-it-Q4_K_M.gguf"
SHA256="04a43a22e8d2003deda5acc262f68ec1005fa76c735a9962a8c77042a74a7d19"
NAME="gemma3-4b-judge"

mkdir -p models
if [ ! -f "models/$FILE" ]; then
  curl -L --fail -o "models/$FILE.part" "https://huggingface.co/$REPO/resolve/$REV/$FILE"
  mv "models/$FILE.part" "models/$FILE"
fi
echo "$SHA256  models/$FILE" | sha256sum --check --quiet || { echo "SHA-256 mismatch: delete models/$FILE and retry"; exit 1; }

ollama create "$NAME" -f scripts/models/gemma3-4b-judge.Modelfile
ollama show "$NAME" | head -20
echo "registered $NAME"
