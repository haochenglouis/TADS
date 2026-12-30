#!/usr/bin/env python3
"""Recompute Table 2 (Epoch 3, seeds 42/43/44, sample std ddof=1) directly from evaluation_logs/."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "evaluation_logs" / "results"
SEEDS = [42, 43, 44]
EPOCH = "e3"

METHODS = [
    ("Completion Length", "completion_dataset"),
    ("k-NN-10", "knn_dataset"),
    ("Random", "random_dataset"),
    ("BM25", "bm25"),
    ("RDS+", "rds_10k_notag"),
    ("LESS", "less_dataset"),
    ("TSDS", "tsds_dataset"),
    ("Align_topic", "distribution_10k_Topic_all_scores_gte_7_refDS2"),
    ("Align_style", "distribution_10k_Style_all_scores_gte_7_refDS2"),
    ("Align_task", "distribution_10k_Task_all_scores_gte_7_refDS2"),
    ("Align_audience", "distribution_10k_Audience_all_scores_gte_7_refDS2"),
]

BENCHMARKS = [
    ("MMLU", "mmlu", "mmlu.average_acc", 100.0),
    ("TruthfulQA", "truthfulqa", "truthfulqa.truth-info acc", 100.0),
    ("GSM", "gsm", "gsm.exact_match", 100.0),
    ("BBH", "bbh", "bbh.average_exact_match", 100.0),
    ("TyDiQA", "tydiqa", "tydiqa.average.f1", 1.0),
]


def mean_std(vals):
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
    return mu, math.sqrt(var)


def main():
    header = ["Methods"] + [b[0] for b in BENCHMARKS] + ["Mean (Avg-5)"]
    print("| " + " | ".join(header) + " |")
    print("| " + " | ".join([":---"] + [":---:"] * (len(header) - 1)) + " |")
    for label, ds in METHODS:
        per_bench = {b[0]: [] for b in BENCHMARKS}
        per_seed_avg = []
        for seed in SEEDS:
            seed_vals = []
            for b_label, b_dir, key, scale in BENCHMARKS:
                p = ROOT / f"s{seed}_{ds}_{EPOCH}" / b_dir / "complete.json"
                val = json.loads(p.read_text())["scores"][key] * scale
                per_bench[b_label].append(val)
                seed_vals.append(val)
            per_seed_avg.append(sum(seed_vals) / len(seed_vals))
        cells = [label]
        for b_label, _, _, _ in BENCHMARKS:
            mu, sd = mean_std(per_bench[b_label])
            cells.append(f"{mu:.2f} ± {sd:.2f}")
        mu, sd = mean_std(per_seed_avg)
        cells.append(f"{mu:.2f} ± {sd:.2f}")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
