#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/results" "$ROOT/plots" "$ROOT/docs/figures"

python -m arithmetic_llm.rank_benchmark   --root "$ROOT"   --num-samples 954   --repeats 2   --batch-size 4   --max-new-tokens 320   --out-json "$ROOT/results/rank_benchmark_adapters_final.json"

python -m arithmetic_llm.plot_rank_tradeoff   --root "$ROOT"   --in-json "$ROOT/results/rank_benchmark_adapters_final.json"   --out-prefix "adapters_final"

# Optional: copy key figures into docs/figures for the report
if [ -f "$ROOT/plots/adapters_final_rank_vs_performance.png" ]; then
  cp "$ROOT/plots/adapters_final_rank_vs_performance.png" "$ROOT/docs/figures/"
fi
if [ -f "$ROOT/plots/adapters_final_rank_vs_speed.png" ]; then
  cp "$ROOT/plots/adapters_final_rank_vs_speed.png" "$ROOT/docs/figures/"
fi

echo "Done. Outputs:"
echo "  results/rank_benchmark_adapters_final.json"
echo "  plots/"
