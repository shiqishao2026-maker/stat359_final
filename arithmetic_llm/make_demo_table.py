import os
import json
import random
from pathlib import Path

import pandas as pd

from arithmetic_llm.evaluator import ModelEvaluator, eval_expression
from arithmetic_llm.generator import ExpressionGenerator

ROOT = "/content/drive/MyDrive/arithmetic_llm"
TOK = f"{ROOT}/data/tokenizer"

# 这里用 merged 模型最简单（不需要 base checkpoint）
MODELS = {
    "r2":  f"{ROOT}/models/instruction_lora_20260303_191409_801269/merged_model.pt",
    "r8":  f"{ROOT}/models/instruction_lora_20260303_193428_336361/merged_model.pt",
    "r32": f"{ROOT}/models/instruction_lora_20260303_195942_906874/merged_model.pt",
}

OUT_DIR = Path(ROOT) / "results" / "demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda"  # 你现在是 cuda
MAX_NEW_TOKENS = 320  # 防止没生成到 Final Result
N = 8  # demo题目数量：建议 6~10，PPT截图不会太挤
SEED = 2026

def gen_problems(n=N, seed=SEED):
    random.seed(seed)
    gen = ExpressionGenerator(max_depth=5, num_range=(1, 20), invalid_rate=0.0)

    items = []
    while len(items) < n:
        expr = gen.generate()
        ex = eval_expression(expr)
        if ex["answer"] == "ERROR":
            continue
        # ex["problem"] 本身就是 "Evaluate: ... <think>"
        items.append({
            "expression": expr,
            "problem": ex["problem"],
            "answer": int(ex["answer"]),
        })
    return items

def run_model(evaluator: ModelEvaluator, prompt: str, max_new_tokens=MAX_NEW_TOKENS) -> str:
    # 关键：max_length 是“总长度上限”，所以我们用 input_len + max_new_tokens
    in_len = len(evaluator.tokenizer.encode(prompt, add_special_tokens=False))
    max_len = in_len + max_new_tokens
    out = evaluator._generate_batch([prompt], max_length=max_len)[0]
    return out

def main():
    problems = gen_problems()

    evaluators = {}
    for name, ckpt in MODELS.items():
        evaluators[name] = ModelEvaluator(
            model_path=ckpt,
            tokenizer_path=TOK,
            base_checkpoint_path=None,
            device=DEVICE,
        )

    rows = []
    full = []

    for item in problems:
        prompt = item["problem"]
        gt = item["answer"]

        row = {
            "expression": item["expression"],
            "answer": gt,
        }
        full_item = {"expression": item["expression"], "answer": gt, "prompt": prompt, "outputs": {}}

        for name, ev in evaluators.items():
            txt = run_model(ev, prompt)
            pred = ev.extract_final_result(txt)
            row[f"{name}_pred"] = pred
            full_item["outputs"][name] = txt

        rows.append(row)
        full.append(full_item)

    df = pd.DataFrame(rows)

    # 保存表格（截图用）
    md_path = OUT_DIR / "demo_table.md"
    df.to_markdown(md_path, index=False)

    # 保存完整输出（你挑更好看的题截图）
    json_path = OUT_DIR / "demo_outputs.json"
    json.dump(full, open(json_path, "w"), indent=2)

    print("Saved:")
    print(md_path)
    print(json_path)
    print("\nDemo table preview:\n")
    print(df)

if __name__ == "__main__":
    main()