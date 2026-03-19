# LoRA Rank Analysis for an Arithmetic LLM (Optimization Track)

This repository evaluates trade-offs between arithmetic reasoning performance and inference efficiency for an instruction-tuned arithmetic LLM adapted with LoRA.
We compare three provided LoRA ranks (r = 2, 8, 32) and produce Rank vs Performance and Rank vs Inference Speed visualizations, plus a concise technical report.

The repository is organized to be reproducible and “recruiter-ready”: clear entry points, pinned dependencies, and scripted evaluation/plotting.

## Project goal and motivation

LoRA rank controls the capacity of low-rank updates. Higher rank can improve reasoning, but increases trainable parameter budget and training cost.
This project asks: how does rank affect (1) exact-match arithmetic accuracy and (2) inference throughput, and what rank choice is practically best?

## Key results (final benchmark)

Adapter benchmark (fixed corpus, n = 954; repeats = 2; batch = 4; max_new_tokens = 320; CUDA):

- r=2: accuracy 49.21%, parse 92.93%, tokens/s 513.20, samples/s 3.495
- r=8: accuracy 54.45%, parse 93.08%, tokens/s 518.06, samples/s 3.527
- r=32: accuracy 56.03%, parse 93.03%, tokens/s 514.49, samples/s 3.498

Interpretation: accuracy increases with rank with diminishing returns; throughput is nearly rank-invariant in this setup.

Figures are available in `docs/figures/`. The technical report PDF is in `reports/`.

## Repository structure

- `arithmetic_llm/`: core python package (training, evaluation, utilities)
- `scripts/`: one-command reproduction scripts
- `data/`: tokenizer and evaluation corpus (small artifacts only)
- `results/`: JSON outputs and evaluation logs (generated)
- `plots/`: generated plots (generated)
- `docs/figures/`: exported figures used by the report
- `reports/`: technical report PDF (and editable `.docx`)

## Environment setup (reproducible)

This repo includes a pinned `requirements.txt` for easy recreation.

Option A: pip (recommended)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import arithmetic_llm; print('OK')"
```

Option B: Poetry (optional)

If you prefer Poetry, you may install Poetry and run:

```bash
pip install poetry
poetry install
poetry run python -c "import arithmetic_llm; print('OK')"
```

Note: if you use Poetry, ensure you are running commands via `poetry run ...` or within an activated virtualenv.

## Checkpoints (models/) via Google Drive

Model checkpoints are large and are not committed to Git. To reproduce results, download the checkpoints from the shared Google Drive folder and place them under `models/` in the repo root.

Shared folder:
https://drive.google.com/drive/folders/1YfBXH94eYslPrUcJdFtsJv6IyIypz9-n?usp=sharing

There are two supported ways to obtain the checkpoints.

### Option A: Download manually (simple)

1) Open the folder link above and download the provided checkpoint files (either as a zip archive, or as folders/files).

2) After downloading, ensure your local repo root contains a directory named `models/` with the following minimum structure:

- `models/foundational_<run_id>/best_model.pt`
- `models/instruction_lora_<run_id_r2>/lora_adapter.pt`
- `models/instruction_lora_<run_id_r8>/lora_adapter.pt`
- `models/instruction_lora_<run_id_r32>/lora_adapter.pt`

Optional (if available in the Drive folder):
- `models/instruction_lora_<run_id_*>/merged_model.pt`

3) Verify that the key files exist:

```bash
ls models
find models -maxdepth 3 -type f -name "*.pt" | sort | head -n 50
```

If you downloaded a single `models.zip`, place it in the repo root and unzip:

```bash
unzip -o models.zip -d .
```

### Option B: Download from command line (Colab / Linux / macOS)

You can use `gdown` to download a Google Drive folder.

1) Install gdown:

```bash
pip install gdown
```

2) Download the entire shared folder:

```bash
gdown --folder "https://drive.google.com/drive/folders/1YfBXH94eYslPrUcJdFtsJv6IyIypz9-n?usp=sharing" -O drive_models_download
```

3) Move contents into `models/`

This step depends on how the Drive folder is organized. Common cases:

Case 1: The folder downloads as checkpoint subfolders directly (e.g., `foundational_...`, `instruction_lora_...`):

```bash
mkdir -p models
mv drive_models_download/* models/
```

Case 2: The folder downloads a nested `models/` directory (e.g., `drive_models_download/models/...`):

```bash
mv drive_models_download/models ./models
```

4) Verify:

```bash
find models -maxdepth 3 -type f -name "*.pt" | sort
```

If you see the expected `best_model.pt` and `lora_adapter.pt` files, you are ready to run reproduction.

## One-command reproduction (recommended)

Prerequisite: `models/` is present (downloaded as described above).

From the repo root:

```bash
bash scripts/run_rank_benchmark.sh
```

This will:
1) run the adapter rank benchmark for r=2/8/32
2) save JSON metrics under `results/`
3) generate plots under `plots/`
4) (optional) copy key figures into `docs/figures/`

Expected outputs:
- `results/rank_benchmark_adapters_final.json`
- `plots/` (generated)
- `docs/figures/` (optional copied figures)

## Detailed step-by-step reproduction

### Step 0: Clone and enter the repo

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd arithmetic-llm-lora-rank
```

### Step 1: Create and activate environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Download checkpoints into models/

Follow the “Checkpoints (models/) via Google Drive” section.

### Step 3: Sanity checks

```bash
python -c "import arithmetic_llm; print('import OK')"
find models -maxdepth 3 -type f -name "*.pt" | head -n 20
```

### Step 4: Run adapter benchmark (Rank vs Performance + Speed)

```bash
export ROOT="$(pwd)"
python -m arithmetic_llm.rank_benchmark   --root "$ROOT"   --num-samples 954   --repeats 2   --batch-size 4   --max-new-tokens 320   --out-json "$ROOT/results/rank_benchmark_adapters_final.json"
```

### Step 5: Generate figures from the benchmark JSON

```bash
python -m arithmetic_llm.plot_rank_tradeoff   --root "$ROOT"   --in-json "$ROOT/results/rank_benchmark_adapters_final.json"   --out-prefix "adapters_final"
```

Outputs (examples):
- `plots/adapters_final_rank_vs_performance.png`
- `plots/adapters_final_rank_vs_speed.png`

### Step 6: Optional instructor-style merged evaluation (sanity check)

If you have `merged_model.pt` checkpoints, update the placeholder paths in `scripts/run_merged_eval.sh`, then run:

```bash
bash scripts/run_merged_eval.sh
```

Note: if `--num-samples` is small, merged evaluation can be noisy because expressions are regenerated each run.

## Script interfaces and help text

All main scripts expose command-line arguments. Examples:

```bash
python -m arithmetic_llm.rank_benchmark --help
python -m arithmetic_llm.plot_rank_tradeoff --help
python -m arithmetic_llm.run_evaluation --help
```

## Output management

- Checkpoints: `models/` (not committed to Git)
- Benchmark JSON: `results/*.json`
- Figures generated by scripts: `plots/`
- Exported figures used in the report: `docs/figures/`
- Report: `reports/LoRA_Rank_Analysis_Technical_Report.pdf`

To regenerate all figures/tables used in the report:
1) run the benchmark to produce `results/rank_benchmark_adapters_final.json`
2) run the plotting script to generate `plots/*` (or use the one-command script)
3) copy the final figures into `docs/figures/` if you want a stable location for the report

## Known edge case

We observed an edge case where the r=8 checkpoint sometimes “overthinks” constant-only inputs (e.g., `Evaluate: 2`) by hallucinating an extra operation, producing an incorrect final result. This suggests that average accuracy does not fully capture robustness across input types.

## Notes about models in Git

This repository intentionally does not commit `models/` to GitHub because checkpoints are large. Instead, checkpoints are shared via Google Drive and downloaded locally for reproduction.
