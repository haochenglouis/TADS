# Task-Aware Data Selection via Proxy-Label Enhanced Distribution Matching for LLM Finetuning

> ## Updates (2026.12)
>
> Following a self-audit of the camera-ready version, we identified some statistical issues in Table 2: during the rebuttal, a mean column of two runs was inadvertently included when computing `STDEV.P` in Excel, which underestimated the reported standard deviations; in addition, manual-entry and copy-paste errors affected several cells between Excel and Overleaf.
>
> To thoroughly correct Table 2, we re-ran all methods reported in Table 2 on an L40S server using three independent random seeds (`42, 43, 44`) on the full post-split evaluation benchmarks, and uploaded the complete training logs, evaluation logs, selection IDs, and summary spreadsheet in the [`correction/`](correction/) folder.
>
> **The updated results are highly consistent with our original paper, and all main conclusions remain unchanged (even stronger).** Further details, the full corrected Table 2, and clarifications for Tables 8 and 9 are provided in [`correction/README.md`](correction/README.md).

This code is a PyTorch implementation of our ICLR'26 paper "Task-Aware Data Selection via Proxy-Label Enhanced Distribution Matching for LLM Finetuning". [[paper]](https://openreview.net/pdf?id=R40WoYbYab)

## Overview

The pipeline consists of 4 main steps:
1. **Step 1** (§4.1, §5.1): Dataset splitting and target annotation with proxy labels
2. **Step 2** (§4.2): Proxy-label clustering and propagation to source data
3. **Step 3** (§4.3): Keyword extraction, sample scoring, and OOD filtering
4. **Step 4** (§4.4, Appendix D.7): Incremental sampling for distribution matching and multi-domain fusion

## Installation

```bash
pip install -e .
```

## Dataset Preparation

> **Note:** All scripts and commands use paths relative to the repository root, and `data_dir` is resolved against the current working directory. Always run the data-preparation scripts and pipeline commands from the repository root directory.

```bash
# Download evaluation data
bash data/prepare_eval_data.sh

# Download training data
bash data/prepare_train_data.sh
```

## Running the Pipeline

### Full pipeline

```bash
bash scripts/run_pipeline.sh
```

### Step-by-step

```bash
# Step 1: Generate Proxy-Labels
python -m tads.step1                          # run all substeps
python -m tads.step1 --substep split          # split eval datasets (20:80)
python -m tads.step1 --substep merge          # merge target sets into parquet
python -m tads.step1 --substep annotate       # annotate with Qwen2.5-7B-Instruct

# Step 2: Clustering and Propagation
python -m tads.step2                          # run all substeps
python -m tads.step2 --substep cluster        # K-means clustering on tags
python -m tads.step2 --substep cache          # cache BGE-M3 embeddings
python -m tads.step2 --substep propagate      # propagate tags to training set

# Step 3: OOD Filtering
python -m tads.step3                          # run all substeps
python -m tads.step3 --substep extract        # extract keywords from anchors
python -m tads.step3 --substep score          # LLM-based quality scoring
python -m tads.step3 --substep filter         # threshold-based OOD filtering

# Step 4: Selection and Fusion
python -m tads.step4                          # run all substeps
python -m tads.step4 --substep match          # incremental distribution matching (Algorithm 1)
python -m tads.step4 --substep fuse           # multi-domain equal-weight voting fusion
```

### Custom configuration

```bash
python -m tads.step1 --config configs/default.yaml --data-dir /path/to/data
python -m tads.step3 --substep score --batch-size 128
```

## File Structure

```
TADS/
├── configs/
│   └── default.yaml                 # Centralized pipeline configuration
├── src/
│   └── tads/
│       ├── config.py                # Configuration dataclasses and loader
│       ├── vllm_engine.py           # Unified vLLM initialization
│       ├── utils/
│       │   ├── data_io.py           # Data loading/saving (json, parquet, pt)
│       │   ├── tags.py              # Tag normalization, analysis, long-tail detection
│       │   └── embeddings.py        # BGE-M3 encoding and top-k matching
│       ├── step1/                   # §4.1, §5.1: Proxy-label generation
│       │   ├── split_datasets.py    # Split eval datasets 20:80
│       │   ├── merge_targets.py     # Merge target sets to Alpaca format
│       │   └── annotate.py          # LLM annotation (Task/Style/Topic/Audience)
│       ├── step2/                   # §4.2: Clustering and propagation
│       │   ├── cluster_tags.py      # K-means clustering with FAISS
│       │   ├── cache_embeddings.py  # Pre-compute BGE-M3 embeddings
│       │   └── propagate_tags.py    # Assign anchors to training samples
│       ├── step3/                   # §4.3: OOD filtering
│       │   ├── extract_keywords.py  # Extract representative keywords per anchor
│       │   ├── score_samples.py     # LLM-based quality scoring
│       │   └── filter_ood.py        # Threshold filtering
│       └── step4/                   # §4.4, Appendix D.7: Selection
│           ├── distribution_match.py # Incremental sampling (Algorithm 1)
│           └── fusion.py            # Multi-domain voting fusion
├── scripts/
│   └── run_pipeline.sh             # Run full selection pipeline
├── data/                           # Data directory
│   ├── eval/                       # Evaluation datasets
│   └── prepare_*_data.sh           # Download scripts
├── model_finetune/                 # Finetuning & evaluation (see "Finetune & Eval")
│   ├── export_train_file.py        # Materialize step-4 selected IDs into a train file
│   ├── finetune.py                 # LoRA finetuning (open-instruct style)
│   ├── merge_lora.py               # Merge LoRA adapter into the base model
│   ├── run_pipeline.sh             # export -> train -> merge -> eval -> aggregate
│   ├── read_results.py             # Aggregate metrics across benchmarks
│   ├── requirements.txt            # Extra dependencies for finetune & eval
│   └── eval/                       # Benchmark runners (bbh, gsm, mmlu, truthfulqa, tydiqa)
├── consistency_precision_result/   # Annotation quality evaluation (paper Appendix D.2)
│   ├── consistency_gpt_eval.xlsx
│   ├── consistency_human_eval.xlsx
│   ├── precision_gpt_eval.xlsx
│   └── precision_human_eval.xlsx
├── correction/                     # Corrected 3-seed Table 2 & archived logs (2026.12)
│   ├── README.md                   # Detailed clarification, corrected Table 2, and Table 8/9 notes
│   ├── experiments.xlsx            # Summary spreadsheet (Table 2 and Table 9 expanded)
│   ├── summarize_table2.py         # Recompute Table 2 directly from evaluation_logs/
│   ├── training_logs/              # Complete 3-seed training logs (seeds 42, 43, 44)
│   ├── evaluation_logs/            # Complete 3-seed full-benchmark evaluation logs
│   └── selection_ids/              # Selected 10K sample IDs for all methods
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Finetune & Eval

The finetune & eval code lives in [`model_finetune/`](model_finetune/). It is adapted from
[DS2](https://github.com/UCSC-REAL/DS2), which builds on
[open-instruct](https://github.com/allenai/open-instruct) (both Apache-2.0; see
`model_finetune/LICENSE`). Hyperparameters default to the paper setup (Table 14):
LoRA rank 64 / alpha 16 / dropout 0.1, bf16, max sequence length 2048, lr 1e-4 with a
linear schedule and 0.03 warmup ratio, on `meta-llama/Meta-Llama-3.1-8B`.

```bash
# Extra dependencies (on top of the root requirements)
pip install -r model_finetune/requirements.txt

# meta-llama models are gated on Hugging Face:
export HF_TOKEN=<your_token>

# Full pipeline: export selected data -> LoRA finetune -> merge -> evaluate 5 benchmarks
cd model_finetune
THRESHOLD=5 bash run_pipeline.sh
```

`export_train_file.py` joins the sample IDs in `data/selected/fused_10k_gte_<t>.json`
(produced by step 4) back against the training parquet to build the `--train_file` for
`finetune.py`. Evaluation uses the raw benchmark data in `data/eval/` by default; point
`EVAL_DATA_ROOT` at `data/eval/split_eval/` to evaluate strictly on the 80% held-out
splits produced by step 1.

## Citation

```bibtex
@inproceedings{cheng2026tads,
  title={Task-Aware Data Selection via Proxy-Label Enhanced Distribution Matching for LLM Finetuning},
  author={Cheng, Hao and Zhang, Rui and Li, Ling and Di, Na and Wei, Jiaheng and Zhu, Zhaowei and Han, Bo},
  booktitle={International Conference on Learning Representations},
  year={2026}
}
```
