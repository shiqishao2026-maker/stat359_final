# /content/drive/MyDrive/arithmetic_llm/rank_benchmark.py
import argparse
import json
import time
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from .evaluator import ModelEvaluator

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


# ===== 固定目录映射（按你给的文件夹名）=====
DEFAULT_ROOT = "/content/drive/MyDrive/arithmetic_llm"
DEFAULT_FOUNDATIONAL_DIR = "foundational_20260303_172228_464469"
DEFAULT_INSTRUCTION_DIRS = {
    2: "instruction_lora_20260303_191409_801269",
    8: "instruction_lora_20260303_193428_336361",
    32: "instruction_lora_20260303_195942_906874",
}


@dataclass
class BenchResult:
    name: str
    rank: Optional[int]
    is_adapter: bool
    accuracy: float
    parse_rate: float
    avg_gen_tokens: float
    tokens_per_sec: float
    samples_per_sec: float
    seconds_total: float
    num_samples: int
    step_correct_rate: Optional[float]


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _infer_rank_from_checkpoint(path: str) -> Optional[int]:
    # 1) try read from ckpt dict
    try:
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, dict):
            if "metadata" in obj and isinstance(obj["metadata"], dict) and "rank" in obj["metadata"]:
                return int(obj["metadata"]["rank"])
            if "lora_metadata" in obj and isinstance(obj["lora_metadata"], dict) and "rank" in obj["lora_metadata"]:
                return int(obj["lora_metadata"]["rank"])
    except Exception:
        pass
    # 2) fallback by folder name
    for r, folder in DEFAULT_INSTRUCTION_DIRS.items():
        if folder in path:
            return int(r)
    return None


def _is_adapter_checkpoint(path: str) -> bool:
    try:
        obj = torch.load(path, map_location="cpu")
        return isinstance(obj, dict) and ("lora_state" in obj) and ("metadata" in obj)
    except Exception:
        return False


def _read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_testset_from_corpus(
    test_corpus_path: str,
    num_samples: int,
    include_invalid: bool
) -> List[Tuple[str, str, object]]:
    rows = _read_jsonl(test_corpus_path)

    items: List[Tuple[str, str, object]] = []
    for r in rows:
        expr = r.get("expression")
        prob = r.get("problem")
        ans = r.get("answer")
        if expr is None or prob is None:
            continue
        if (ans == "ERROR") and (not include_invalid):
            continue
        items.append((expr, prob, ans))

    return items[:num_samples]


def benchmark_one(
    name: str,
    model_path: str,
    tokenizer_path: str,
    device: str,
    testset: List[Tuple[str, str, object]],
    batch_size: int,
    base_checkpoint: Optional[str],
    repeats: int,
    seed: int,
    max_new_tokens: int,
    bucket_by_length: bool,
    show_progress: bool,
    measure_step_correct: bool,
    warmup_batches: int = 1,
) -> BenchResult:
    evaluator = ModelEvaluator(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        base_checkpoint_path=base_checkpoint,
        device=device,
    )

    # build prompts
    prompts, gts, exprs = [], [], []
    for expr, prob, ans in testset:
        p = prob.strip()
        if "<think>" not in p:
            p = p + " <think>"
        prompts.append(p)
        gts.append(ans)
        exprs.append(expr)

    n = len(prompts)
    if n == 0:
        raise ValueError("Empty testset.")

    # precompute token lengths for bucketing + dynamic max_length
    # 注意：这里用 encode(add_special_tokens=False) 和 evaluator 内部一致
    lengths = [len(evaluator.tokenizer.encode(p, add_special_tokens=False)) for p in prompts]

    # optionally bucket by length (sort)
    indices = list(range(n))
    if bucket_by_length:
        indices.sort(key=lambda i: lengths[i])

    prompts = [prompts[i] for i in indices]
    gts = [gts[i] for i in indices]
    exprs = [exprs[i] for i in indices]
    lengths = [lengths[i] for i in indices]

    total_seconds = 0.0
    total_tokens = 0.0
    total_correct = 0
    total_parseable = 0
    total_step_ok = 0
    total_step_cnt = 0

    total_batches = (n + batch_size - 1) // batch_size

    # warmup（不计入测速）
    if warmup_batches > 0:
        warm_end = min(n, warmup_batches * batch_size)
        warm_batch = prompts[:warm_end]
        warm_max_in = max(lengths[:warm_end])
        warm_max_len = warm_max_in + max_new_tokens
        _ = evaluator._generate_batch(warm_batch, max_length=warm_max_len)

    for rep in range(repeats):
        random.seed(seed + rep)
        torch.manual_seed(seed + rep)

        if show_progress:
            print(f"\n[{name}] repeat {rep+1}/{repeats} | samples={n} | batch={batch_size} | buckets={bucket_by_length}")

        _sync(device)
        t0 = time.perf_counter()

        generated_texts: List[str] = []
        batch_iter = range(0, n, batch_size)
        if show_progress and tqdm is not None:
            batch_iter = tqdm(batch_iter, total=total_batches, desc=f"{name} rep {rep+1}/{repeats}", leave=True)

        for i in batch_iter:
            batch_prompts = prompts[i:i + batch_size]
            batch_lens = lengths[i:i + batch_size]
            max_in = max(batch_lens)
            # 核心：确保“每条样本都有 max_new_tokens 的生成空间”
            max_len = max_in + max_new_tokens
            outs = evaluator._generate_batch(batch_prompts, max_length=max_len)
            generated_texts.extend(outs)

        _sync(device)
        t1 = time.perf_counter()
        seconds = t1 - t0

        correct = 0
        parseable = 0
        gen_tokens = 0
        step_ok = 0
        step_cnt = 0

        for expr, gt, txt in zip(exprs, gts, generated_texts):
            pred = evaluator.extract_final_result(txt)
            if pred is not None:
                parseable += 1
                if (gt == "ERROR" and pred == "ERROR") or (gt != "ERROR" and pred == gt):
                    correct += 1

            gen_tokens += len(evaluator.tokenizer.encode(txt, add_special_tokens=False))

            if measure_step_correct and gt != "ERROR":
                step_cnt += 1
                if evaluator.verify_reasoning_steps(expr, txt):
                    step_ok += 1

        total_seconds += seconds
        total_tokens += gen_tokens
        total_correct += correct
        total_parseable += parseable
        total_step_ok += step_ok
        total_step_cnt += step_cnt

        if show_progress:
            tps = gen_tokens / seconds if seconds > 0 else 0.0
            sps = n / seconds if seconds > 0 else 0.0
            print(f"[{name}] rep {rep+1}/{repeats} done | time={seconds:.2f}s | tokens/s={tps:.1f} | samples/s={sps:.2f} | parse={100*parseable/n:.1f}%")

    avg_seconds = total_seconds / repeats
    avg_tokens = total_tokens / repeats

    tokens_per_sec = avg_tokens / avg_seconds if avg_seconds > 0 else 0.0
    samples_per_sec = n / avg_seconds if avg_seconds > 0 else 0.0

    accuracy = 100.0 * (total_correct / repeats) / n
    parse_rate = 100.0 * (total_parseable / repeats) / n
    avg_gen_tokens = avg_tokens / n

    step_correct_rate = None
    if measure_step_correct and total_step_cnt > 0:
        step_correct_rate = 100.0 * (total_step_ok / repeats) / total_step_cnt

    return BenchResult(
        name=name,
        rank=_infer_rank_from_checkpoint(model_path),
        is_adapter=_is_adapter_checkpoint(model_path),
        accuracy=accuracy,
        parse_rate=parse_rate,
        avg_gen_tokens=avg_gen_tokens,
        tokens_per_sec=tokens_per_sec,
        samples_per_sec=samples_per_sec,
        seconds_total=avg_seconds,
        num_samples=n,
        step_correct_rate=step_correct_rate,
    )


def _default_models(root: Path):
    base = str(root / "models" / DEFAULT_FOUNDATIONAL_DIR / "best_model.pt")
    out = []
    for r in [2, 8, 32]:
        folder = DEFAULT_INSTRUCTION_DIRS[r]
        out.append({
            "name": f"r{r}-adapter",
            "rank": r,
            "model": str(root / "models" / folder / "lora_adapter.pt"),
            "base": base,
        })
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default=DEFAULT_ROOT)
    p.add_argument("--tokenizer-path", type=str, default=None)
    p.add_argument("--test-corpus", type=str, default=None)

    p.add_argument("--device", default="auto")
    p.add_argument("--num-samples", type=int, default=500)
    p.add_argument("--include-invalid", action="store_true")

    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=123)

    # 核心新增：用“新增 token 数”控制生成空间（推荐 256）
    p.add_argument("--max-new-tokens", type=int, default=256)

    # 核心新增：按输入长度分桶（默认开启）
    p.add_argument("--no-bucket", action="store_true", help="Disable length bucketing")

    # 输出/进度
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--no-progress", action="store_true")

    # 可选：如果你想测 step_correct_rate（默认 True，但很多模型不按 Step 格式输出会是 0）
    p.add_argument("--no-step-check", action="store_true")

    args = p.parse_args()
    root = Path(args.root)

    tokenizer_path = args.tokenizer_path or str(root / "data" / "tokenizer")
    test_corpus_path = args.test_corpus or str(root / "data" / "instruction_corpus_test.txt")
    out_json = args.out_json or str(root / "results" / "rank_benchmark_adapters_final.json")

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = args.device

    show_progress = not args.no_progress
    bucket_by_length = not args.no_bucket
    measure_step_correct = not args.no_step_check

    testset = build_testset_from_corpus(
        test_corpus_path=test_corpus_path,
        num_samples=args.num_samples,
        include_invalid=args.include_invalid
    )

    models = _default_models(root)

    if show_progress:
        print(f"Device: {device}")
        print(f"Tokenizer: {tokenizer_path}")
        print(f"Test corpus: {test_corpus_path}")
        print(f"Samples={args.num_samples} repeats={args.repeats} batch={args.batch_size} max_new_tokens={args.max_new_tokens} bucket={bucket_by_length}")

    results = []
    model_iter = models
    if show_progress and tqdm is not None:
        model_iter = tqdm(models, desc="Models", leave=True)

    for m in model_iter:
        results.append(asdict(benchmark_one(
            name=m["name"],
            model_path=m["model"],
            base_checkpoint=m.get("base"),
            tokenizer_path=tokenizer_path,
            device=device,
            testset=testset,
            batch_size=args.batch_size,
            repeats=args.repeats,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            bucket_by_length=bucket_by_length,
            show_progress=show_progress,
            measure_step_correct=measure_step_correct,
        )))

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"root": str(root), "device": device, "results": results}, f, indent=2)

    print(f"\nSaved: {out_json}")
    for r in results:
        print(r)


if __name__ == "__main__":
    main()