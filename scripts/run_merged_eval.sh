#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOK="$ROOT/data/tokenizer"

mkdir -p "$ROOT/results"

# Update these paths to your local merged checkpoints
R2="$ROOT/models/instruction_lora_20260303_191409_801269/merged_model.pt"
R8="$ROOT/models/instruction_lora_20260303_193428_336361/merged_model.pt"
R32="$ROOT/models/instruction_lora_20260303_195942_906874/merged_model.pt"

python -m arithmetic_llm.run_evaluation   --model-path "$R2"   --tokenizer-path "$TOK"   --max-gen-length 512   --num-samples 100   --batch-size 1   --output-dir "$ROOT/results/eval_merged_r2"

python -m arithmetic_llm.run_evaluation   --model-path "$R8"   --tokenizer-path "$TOK"   --max-gen-length 512   --num-samples 100   --batch-size 1   --output-dir "$ROOT/results/eval_merged_r8"

python -m arithmetic_llm.run_evaluation   --model-path "$R32"   --tokenizer-path "$TOK"   --max-gen-length 512   --num-samples 100   --batch-size 1   --output-dir "$ROOT/results/eval_merged_r32"

echo "Done. Check results/eval_merged_*"
