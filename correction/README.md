## Clarification and Correction

### Table 2

Following a self-audit of the camera-ready version, we identified some statistical issues in Table 2: during the rebuttal, a mean column of two runs was inadvertently included when computing `STDEV.P` in Excel, which underestimated the reported standard deviations; in addition, manual-entry and copy-paste errors affected several cells between Excel and Overleaf.

To thoroughly correct Table 2, we re-ran all methods reported in Table 2 on an L40S server using **three independent random seeds (`42, 43, 44`)** (reporting **Epoch 3** checkpoints to match Table 14; Epoch 5 checkpoints are also archived in `evaluation_logs/` for reference). While the original AutoDL H20 runs used `open-instruct`'s default benchmark subsampling on some tasks, here we evaluated all methods uniformly on the **full post-target-split evaluation benchmarks**:

* **MMLU:** 11,250 examples (`average_acc`)
* **TruthfulQA:** 632 examples (`truth-info acc` via `open-instruct`'s `allenai/truthfulqa-truth-judge-llama2-7B` and `allenai/truthfulqa-info-judge-llama2-7B` judges, correcting the "exact match" phrasing in Section 5.2)
* **GSM8K:** 1,056 examples (`exact_match`, 8-shot)
* **BBH:** 5,210 examples (`average_exact_match`)
* **TyDiQA:** 4,062 examples (`average.f1`, 1-shot)

All results below report **mean ± sample standard deviation (`ddof = 1`)** across seeds `42, 43, 44` at Epoch 3, matching `experiments.xlsx` (sheet: `Table 2`) and verifiable directly from `evaluation_logs/` via `python3 summarize_table2.py`:

| Methods | MMLU | TruthfulQA | GSM | BBH | TyDiQA | Mean (Avg-5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Completion Length | 63.21 ± 0.20 | 10.34 ± 6.44 | 58.46 ± 0.30 | 65.56 ± 0.10 | 69.59 ± 0.37 | 53.43 ± 1.35 |
| k-NN-10 | 61.61 ± 0.56 | 39.40 ± 3.99 | 59.44 ± 0.86 | **65.96 ± 0.43** | 69.48 ± 0.96 | 59.18 ± 0.65 |
| Random | 63.81 ± 0.17 | 33.86 ± 9.59 | 59.34 ± 0.85 | 65.49 ± 0.85 | 68.38 ± 0.27 | 58.18 ± 1.91 |
| BM25 | 63.50 ± 0.32 | 13.71 ± 6.76 | 59.22 ± 0.33 | 65.01 ± 0.47 | 68.59 ± 0.84 | 54.01 ± 1.17 |
| RDS+ | 64.25 ± 0.12 | 3.85 ± 0.33 | 59.15 ± 0.83 | 64.85 ± 0.40 | 67.26 ± 0.32 | 51.87 ± 0.18 |
| LESS | 62.93 ± 0.63 | 25.69 ± 11.57 | 57.51 ± 0.60 | 65.10 ± 0.37 | 69.67 ± 0.30 | 56.18 ± 2.20 |
| TSDS | 63.85 ± 0.34 | 42.93 ± 1.68 | 59.09 ± 0.49 | 64.88 ± 0.81 | **70.11 ± 0.05** | 60.17 ± 0.54 |
| Align_topic | 64.05 ± 0.07 | 46.57 ± 1.83 | 61.05 ± 0.77 | 64.09 ± 0.36 | 68.36 ± 0.43 | 60.82 ± 0.32 |
| Align_style | 64.09 ± 0.17 | **47.78 ± 0.95** | 60.89 ± 1.34 | 64.76 ± 0.49 | 68.46 ± 0.19 | 61.20 ± 0.06 |
| Align_task | 64.39 ± 0.14 | 46.15 ± 2.63 | **61.24 ± 0.47** | 64.87 ± 0.36 | 68.69 ± 0.54 | 61.07 ± 0.46 |
| Align_audience | **64.68 ± 0.16** | **47.78 ± 2.39** | 60.98 ± 0.41 | 64.72 ± 0.30 | 68.75 ± 0.41 | **61.38 ± 0.63** |

**Key Takeaways & Additional Notes:**
* **Conclusions remain unchanged:** Across the five benchmarks, our alignment-based methods (`min score ≥ 7`) achieve the best performance on MMLU, TruthfulQA, and GSM8K, and occupy the top four positions on overall 5-benchmark average (`60.82–61.38` vs. best baseline TSDS at `60.17`).
* **TruthfulQA MC2 consistency:** In `evaluation_logs/`, TruthfulQA `MC2` scores are also logged alongside `truth-info acc`. Our four alignment-based methods likewise occupy the top four positions on `MC2` (`Align_style`: `47.05 ± 0.77`, `Align_topic`: `46.71 ± 0.38`, `Align_audience`: `46.50 ± 0.43`, `Align_task`: `46.40 ± 0.92`, vs. baselines `41.51–45.54`).
* **Archived artifacts:** Complete training logs (`training_logs/`), evaluation logs (`evaluation_logs/`), selected sample IDs (`selection_ids/`), and the summary spreadsheet (`experiments.xlsx`) are included in this folder.

### Table 8

The values in Table 8 are computed from the `consistency_precision_result/` folder in the repository.

### Table 9

During the rebuttal, we reran all Table 9 experiments from scratch (`min score ≥ 6`). The reported numbers are averaged across the four label domains. We did not previously include the per-label-domain breakdown in the paper; we now provide the complete per-domain results in `experiments.xlsx` (sheet: `Table 9 (expand)`).

### Evaluation Size

In the original paper, we used `open-instruct` (via `model_finetune/run_pipeline.sh`) to evaluate model performance on the benchmarks. Following `open-instruct`'s default evaluation script, several benchmarks were evaluated on randomly sampled subsets rather than the full splits (`--max_num_examples 200` on GSM8K, `--max_num_examples_per_task 40` on BBH, and `--max_num_examples_per_lang 100` on TyDiQA). Although these settings were specified in our repository scripts, we did not describe them explicitly in the paper; we apologize for this lack of clarity. In the corrected Table 2 above, all benchmarks are evaluated on their full post-split evaluation sets without subsampling.
