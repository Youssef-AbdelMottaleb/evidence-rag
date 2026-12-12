#!/usr/bin/env bash
# Register the experiment's local models with Ollama from pinned GGUF files.
#
# Why not `ollama pull`? The Ollama registry refuses downloads from Ollama 0.17.x ("requires a newer
# version of Ollama"), and upgrading needs root. Importing from pinned Hugging Face files works on
# 0.17 and is more reproducible: the exact weights are fixed by revision and SHA-256 below.
#
#   bash scripts/setup_models.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models

# name | HF repo | revision | file | sha256 | Modelfile
MODELS=(
  "gemma3-4b-judge|unsloth/gemma-3-4b-it-GGUF|5a3566e716d80f709ed7b79817eaf7733d2a1fce|gemma-3-4b-it-Q4_K_M.gguf|04a43a22e8d2003deda5acc262f68ec1005fa76c735a9962a8c77042a74a7d19|scripts/models/gemma3-4b-judge.Modelfile"
  "qwen3-4b-instruct-2507|unsloth/Qwen3-4B-Instruct-2507-GGUF|a06e946bb6b655725eafa393f4a9745d460374c9|Qwen3-4B-Instruct-2507-Q4_K_M.gguf|3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597|scripts/models/qwen3-4b-instruct-2507.Modelfile"
)

for entry in "${MODELS[@]}"; do
  IFS='|' read -r name repo rev file sha modelfile <<< "$entry"
  if ! echo "$sha  models/$file" | sha256sum --check --quiet 2>/dev/null; then
    curl -L --fail -C - -o "models/$file" "https://huggingface.co/$repo/resolve/$rev/$file"
    echo "$sha  models/$file" | sha256sum --check --quiet || { echo "SHA-256 mismatch for $file: delete it and retry"; exit 1; }
  fi
  ollama create "$name" -f "$modelfile"
  echo "registered $name ($repo@${rev:0:8})"
done
ollama list
