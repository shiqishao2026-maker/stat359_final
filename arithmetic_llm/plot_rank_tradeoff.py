# /content/drive/MyDrive/arithmetic_llm/plot_rank_tradeoff.py
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default="/content/drive/MyDrive/arithmetic_llm")
    p.add_argument("--in-json", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--out-prefix", type=str, default="adapters_20260303")
    args = p.parse_args()

    root = Path(args.root)
    in_json = args.in_json or str(root / "results" / "rank_benchmark_adapters.json")
    out_dir = Path(args.out_dir or (root / "plots"))
    out_dir.mkdir(parents=True, exist_ok=True)

    obj = json.load(open(in_json, "r"))
    rows = obj["results"]

    rows = [r for r in rows if r.get("rank") is not None]
    rows.sort(key=lambda r: r["rank"])

    ranks = [r["rank"] for r in rows]
    acc = [r["accuracy"] for r in rows]
    tps = [r["tokens_per_sec"] for r in rows]

    # Rank vs Performance
    plt.figure()
    plt.plot(ranks, acc, marker="o")
    plt.xlabel("LoRA Rank (r)")
    plt.ylabel("Exact Match Accuracy (%)")
    plt.title("Rank vs Task Performance")
    p1 = out_dir / f"{args.out_prefix}_rank_vs_performance.png"
    plt.savefig(p1, dpi=200, bbox_inches="tight")

    # Rank vs Speed
    plt.figure()
    plt.plot(ranks, tps, marker="o")
    plt.xlabel("LoRA Rank (r)")
    plt.ylabel("Tokens / sec")
    plt.title("Rank vs Inference Speed")
    p2 = out_dir / f"{args.out_prefix}_rank_vs_speed.png"
    plt.savefig(p2, dpi=200, bbox_inches="tight")

    print("Saved plots:", str(p1), str(p2))


if __name__ == "__main__":
    main()