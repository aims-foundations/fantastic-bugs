# Fantastic Bugs and Where to Find Them in AI Benchmarks

**NeurIPS 2025**

**Authors:** Sang Truong, Yuheng Tu, Michael Hardy, Anka Reuel, Zeyu Tang, Jirayu Burapacheep, Jonathan Perera, Chibuike Uwakwe, Ben Domingue, Nick Haber, Sanmi Koyejo

## Overview

This project provides tools for detecting problematic items (questions) in AI benchmark datasets using:
1. **Statistical metrics** - Tetrachoric correlation, item scalability, item-total correlation
2. **LLM-based validation** - Using LLMs to identify ambiguous questions, incorrect answer keys, and grading issues

## Requirements

- Python 3.10
- CUDA-compatible GPU (for flash-attn and vLLM)
- Multi-core CPU recommended (analysis scripts use 64 parallel workers by default)

**Note:** The flash-attn wheel in requirements.txt is built for CUDA 12.2 and PyTorch 2.3. If you encounter compatibility issues with PyTorch 2.4.0, install flash-attn separately matching your CUDA/PyTorch version.

## Installation

```bash
conda create -n fantastic-bugs python=3.10 -y
conda activate fantastic-bugs
pip install -r requirements.txt
```

## Data

This project uses the [`stair-lab/fantastic-bugs`](https://huggingface.co/datasets/stair-lab/fantastic-bugs) dataset from HuggingFace Hub.

**Repository structure on HuggingFace:**
```
fantastic-bugs/
├── data/                    # Curated output (404 anomalous items with expert reviews)
│   └── *.parquet
└── raw/                     # Raw input data for running analysis
    ├── *_results.pkl        # Binary response matrices (models × items)
    ├── model_info.csv       # Model metadata
    └── long.pkl             # Detailed response data
```

The dataset is automatically downloaded when running the analysis scripts.

## Project Structure

```
fantastic-bugs/
├── src/                           # Main package
│   ├── __init__.py
│   ├── config.py                  # Dataset mappings and constants
│   ├── metrics.py                 # Scalability coefficient calculations
│   ├── analyze.py                 # Main analysis pipeline
│   └── llm_judge.py               # LLM-based validity judgment
│
├── scripts/
│   ├── run_analysis.py            # CLI for statistical analysis
│   ├── generate_figures.py        # Unified figure generation
│   ├── run_llm_judge.py           # CLI for LLM-based validation
│   └── data_preparation/          # Dataset building scripts (rarely needed)
│
├── result/                        # Output directory (gitignored)
├── requirements.txt
└── README.md
```

## Reproducing Paper Results

### Statistical Analysis (Figures 1-2)

**Figure 1(a) - Sensitivity Analysis:**
```bash
python scripts/run_analysis.py --dataset gsm
python scripts/generate_figures.py --figure sensitivity --dataset gsm
```

**Figure 2(a) - Test-taker Number Sensitivity:**
```bash
python scripts/run_analysis.py --dataset gsm --inspect testtaker_num
python scripts/generate_figures.py --figure testtaker_num --dataset gsm
```

**Figure 2(b) - Creator Organization Sensitivity:**
```bash
python scripts/run_analysis.py --dataset gsm --inspect creator_organization
python scripts/generate_figures.py --figure creator_org --dataset gsm
```

**Figure 2(c) - Model Parameter Count Sensitivity:**
```bash
python scripts/run_analysis.py --dataset gsm --inspect num_parameters
python scripts/generate_figures.py --figure num_params --dataset gsm
```

### LLM-based Validation

Run the LLM judge to identify validity issues in benchmark questions:

```bash
# Requires OPENAI_API_KEY environment variable or .env file
python scripts/run_llm_judge.py --dataset gsm --api openai --model o1-2024-12-17

# Test with limited prompts
python scripts/run_llm_judge.py --dataset gsm --num-prompts 10
```

## Supported Datasets

| Dataset | Description | Shape (models × items) |
|---------|-------------|------------------------|
| `gsm` | GSM8K math benchmark | 90 × 997 |
| `mmlumath` | MMLU Math subset | 79 × 271 |
| `airbench` | AIR Bench 2024 | 41 × 5693 |
| `thaiexam` | Thai Exam | 40 × 560 |
| `medqa` | MedQA | 91 × 998 |
| `legalbench` | LegalBench | 91 × 1997 |
| `wikifact` | WikiFact | 67 × 5512 |
| `openbookqa` | OpenBookQA | 91 × 500 |
| `boolq` | BoolQ | 67 × 3316 |
| `bbq` | BBQ | 42 × 1000 |

## API Reference

### Statistical Analysis

```python
from src.analyze import analyze

# Run analysis on a DataFrame
results = analyze(df)  # Returns DataFrame with metrics and voting results
```

### LLM Judge

```python
from src.llm_judge import run_llm_judge

# Run LLM-based validation
results = run_llm_judge(
    dataset="gsm",
    api_name="openai",
    model_name="o1-2024-12-17",
    num_prompts=10  # Optional: limit number of prompts
)
```

## Metrics

The analysis computes the following metrics for each benchmark item:

- **Tetrachoric Correlation**: Item-to-item correlations assuming underlying normality
- **Item Scalability (Mokken)**: How well items scale together
- **Item-Total Correlation**: Correlation between item and total score
- **Prediction Variance**: Variance in model predictions
- **Fleiss' Kappa**: Inter-rater reliability

Voting schemes combine these metrics:
- **Majority Vote**: Item flagged if ≥2 metrics flag it
- **OR Vote**: Item flagged if ≥1 metric flags it
- **AND Vote**: Item flagged if all metrics flag it

## Citation

```bibtex
@inproceedings{truong2025fantastic,
  title={Fantastic Bugs and Where to Find Them in AI Benchmarks},
  author={Truong, Sang and Tu, Yuheng and Hardy, Michael and Reuel, Anka and Tang, Zeyu and Burapacheep, Jirayu and Perera, Jonathan and Uwakwe, Chibuike and Domingue, Ben and Haber, Nick and Koyejo, Sanmi},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
