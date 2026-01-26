# Fantastic Bugs and Where to Find Them in AI Benchmarks

<p align="center">
  <a href="https://arxiv.org/abs/2511.16842"><img src="https://img.shields.io/badge/arXiv-2511.16842-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/stair-lab/fantastic-bugs"><img src="https://img.shields.io/badge/🤗%20Dataset-fantastic--bugs-yellow" alt="HuggingFace Dataset"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+"></a>
  <a href="https://neurips.cc/"><img src="https://img.shields.io/badge/NeurIPS-2025-purple.svg" alt="NeurIPS 2025"></a>
</p>

<p align="center">
  <strong>A framework for detecting invalid questions in AI benchmarks using measurement-theoretic methods and LLM-based validation.</strong>
</p>

---

## 🎯 What This Project Does

AI benchmarks like GSM8K and MMLU contain **invalid questions** that can distort model rankings. This toolkit helps you:

1. **Detect problematic questions** using statistical signals (tetrachoric correlation, item scalability, item-total correlation)
2. **Validate questions with LLMs** that identify ambiguous wording, incorrect answer keys, and grading issues
3. **Prioritize expert review** by flagging the most suspicious items first

**Key Finding**: In GSM8K, ~5% of questions are invalid. Before revision, DeepSeek-R1 ranked 3rd-lowest; after fixing invalid questions, it rose to 2nd place!

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         FANTASTIC BUGS PIPELINE                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌──────────────────┐      ┌──────────────────┐      ┌──────────────────┐  │
│   │   Response Data  │      │  Statistical     │      │   Flagged Items  │  │
│   │  (Models × Items)│ ──▶  │  Analysis        │ ──▶  │   for Review     │  │
│   │                  │      │                  │      │                  │  │
│   │  • GSM8K         │      │  • Tetrachoric   │      │  • Anomaly       │  │
│   │  • MMLU          │      │    Correlation   │      │    Scores        │  │
│   │  • MedQA         │      │  • Item          │      │  • Voting        │  │
│   │  • AIR-Bench     │      │    Scalability   │      │    Results       │  │
│   │  • ThaiExam      │      │  • Item-Total    │      │  • Rankings      │  │
│   │  • ...           │      │    Correlation   │      │                  │  │
│   └──────────────────┘      └──────────────────┘      └────────┬─────────┘  │
│                                                                 │            │
│                                                                 ▼            │
│                             ┌──────────────────┐      ┌──────────────────┐  │
│                             │  Expert Review   │ ◀──  │   LLM Judge      │  │
│                             │                  │      │   (Optional)     │  │
│                             │  • Ambiguous Q   │      │                  │  │
│                             │  • Wrong Keys    │      │  • GPT-4/O1      │  │
│                             │  • Grading Bugs  │      │  • Claude        │  │
│                             └──────────────────┘      └──────────────────┘  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### The Core Idea

If a benchmark measures a **single underlying ability** (unidimensionality), then:
- ✅ Questions answered correctly by one model should correlate with questions answered correctly by others
- ✅ Each question should positively correlate with the total score
- ❌ When these statistics are **negative or anomalously low**, the question is likely invalid

---

## 💻 CPU-Only Support

> This project can run fully on CPU. No GPU required for the core functionality.

### What Works on CPU vs GPU

| Feature | CPU | GPU | Notes |
|---------|:---:|:---:|-------|
| Statistical Analysis | ✅ | ✅ | All metrics (tetrachoric, scalability, item-total) |
| LLM Judge (API-based) | ✅ | ✅ | Uses OpenAI/Anthropic/Together remote APIs |
| LLM Judge (Local vLLM) | ❌ | ✅ | Requires CUDA + vLLM |
| Figure Generation | ✅ | ✅ | matplotlib/seaborn visualizations |
| Sensitivity Analyses | ✅ | ✅ | All `--inspect` modes |
| Data Preparation | ✅ | ✅ | Building datasets from HuggingFace |
| Unit Tests | ✅ | ✅ | All 61+ tests pass |

### CPU-Only Setup (Recommended for Most Users)

**Option 1: Using Conda (if available)**
```bash
# Step 1: Create conda environment
conda create -n fantastic-bugs python=3.10 -y
conda activate fantastic-bugs

# Step 2: Clone the repository
git clone https://github.com/sangttruong/fantastic-bugs.git
cd fantastic-bugs

# Step 3: Install core dependencies (CPU-only, ~30 seconds)
pip install -e .

# Step 4: (Optional) Add LLM API support for validation
pip install -e ".[llm]"

# Step 5: (Optional) Add visualization support for figures
pip install -e ".[viz]"

# Or install both at once:
pip install -e ".[llm,viz]"
```

**Option 2: Using Python venv (no Conda required)**
```bash
# Step 1: Clone the repository
git clone https://github.com/sangttruong/fantastic-bugs.git
cd fantastic-bugs

# Step 2: Create virtual environment (requires Python 3.10+)
python3.10 -m venv venv   # or python3.11, python3.12
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Step 3: Install core dependencies
pip install -e .

# Step 4: (Optional) Add LLM API + visualization support
pip install -e ".[llm,viz]"
```

### What You Can Do on CPU

```bash
# 1. Analyze any benchmark for invalid questions
python scripts/run_analysis.py --dataset gsm
python scripts/run_analysis.py --dataset mmlumath
python scripts/run_analysis.py --dataset airbench

# 2. Run sensitivity analyses (for paper figures)
python scripts/run_analysis.py --dataset gsm --inspect testtaker_num
python scripts/run_analysis.py --dataset gsm --inspect creator_organization

# 3. Generate paper figures
python scripts/generate_figures.py --figure sensitivity --dataset gsm

# 4. Use LLM judge via API (no GPU needed!)
export OPENAI_API_KEY="sk-..."
python scripts/run_llm_judge.py --dataset gsm --api openai --model gpt-4o

# 5. Run all tests
pytest tests/ -v
```

### When Do You Need a GPU?

Only if you want to run LLMs **locally** using vLLM instead of using API providers:

```bash
# GPU installation (Linux + CUDA only)
pip install -e ".[gpu]"

# This adds: torch, vllm, flash-attn, transformers
```

---

## 🚀 Quick Start (5 Minutes)

### Installation

**Option A: CPU-Only**
```bash
# Create environment
conda create -n fantastic-bugs python=3.10 -y
conda activate fantastic-bugs

# Clone and install
git clone https://github.com/sangttruong/fantastic-bugs.git
cd fantastic-bugs
pip install -e .

# Optional: Add LLM API + visualization support
pip install -e ".[llm,viz]"
```

**Option B: Full Installation (With GPU/Local LLM Support)**
```bash
# Create environment
conda create -n fantastic-bugs python=3.10 -y
conda activate fantastic-bugs

# Clone and install everything
git clone https://github.com/sangttruong/fantastic-bugs.git
cd fantastic-bugs
pip install -e ".[all]"
```

**Option C: Legacy Installation (Original requirements.txt)**
```bash
conda create -n fantastic-bugs python=3.10 -y
conda activate fantastic-bugs
git clone https://github.com/sangttruong/fantastic-bugs.git
cd fantastic-bugs
pip install -r requirements.txt
```

### Run Your First Analysis

```bash
# Analyze GSM8K benchmark (downloads data automatically)
python scripts/run_analysis.py --dataset gsm

# View results
cat result/gsm/gsm.csv | head -20
```

### Minimal Python Example

```python
from huggingface_hub import snapshot_download
import pandas as pd
from src.analyze import analyze

# Download data
folder = snapshot_download(repo_id="stair-lab/fantastic-bugs", repo_type="dataset")

# Load GSM8K response matrix
df = pd.read_pickle(f"{folder}/raw/lite_gsm_results_enhanced.pkl")
print(f"Shape: {df.shape}")  # (90 models, 997 questions)

# Run analysis
results = analyze(df)

# View top 10 most suspicious questions
suspicious = results.sort_values('tetrachoric').head(10)
print(suspicious[['input.text', 'tetrachoric', 'majority_vote']])
```

---

## 📊 Supported Datasets

| Dataset | Description | Models × Items | Domain |
|---------|-------------|----------------|--------|
| `gsm` | GSM8K math reasoning | 90 × 997 | Math |
| `mmlumath` | MMLU High School Math | 79 × 271 | Math |
| `airbench` | AIR-Bench 2024 (AI Safety) | 41 × 5693 | Safety |
| `thaiexam` | Thai language exams | 40 × 560 | Multilingual |
| `medqa` | Medical board questions | 91 × 998 | Medicine |
| `mmluclinical` | MMLU Clinical Knowledge | 79 × 252 | Medicine |
| `mmlumedicine` | MMLU Professional Medicine | 79 × 261 | Medicine |
| `mmlu5subject` | MMLU (5 subjects) | 91 × 565 | General |
| `legalbench` | Legal reasoning | 91 × 1997 | Law |
| `openbookqa` | Commonsense QA | 91 × 500 | Commonsense |
| `wikifact` | Factual knowledge | 67 × 5512 | Knowledge |
| `boolq` | Boolean questions | 67 × 3316 | Reading |
| `bbq` | Bias Benchmark | 42 × 1000 | Bias |

---

## 📖 Detailed Usage

### Statistical Analysis

#### Basic Analysis
```bash
# Analyze a specific dataset
python scripts/run_analysis.py --dataset gsm

# Output: result/gsm/gsm.csv
```

#### Sensitivity Analyses (for Paper Figures)

```bash
# Figure 2(a): How does detection improve with more models?
python scripts/run_analysis.py --dataset gsm --inspect testtaker_num

# Figure 2(b): How does organizational diversity affect detection?
python scripts/run_analysis.py --dataset gsm --inspect creator_organization

# Figure 2(c): How does model size affect detection?
python scripts/run_analysis.py --dataset gsm --inspect num_parameters

# Generate figures
python scripts/generate_figures.py --figure sensitivity --dataset gsm
python scripts/generate_figures.py --figure testtaker_num --dataset gsm
```

### LLM-Based Validation

The LLM judge provides a "first pass" review, achieving **98% precision** on GSM8K:

```bash
# Set your API key
export OPENAI_API_KEY="your-key-here"

# Run LLM judge on GSM8K
python scripts/run_llm_judge.py --dataset gsm --api openai --model o1-2024-12-17

# Test with limited prompts first
python scripts/run_llm_judge.py --dataset gsm --num-prompts 10
```

**Supported APIs:**
- `openai` - OpenAI (GPT-4, O1, etc.)
- `anthropic` - Anthropic (Claude)
- `together` - Together AI

---

## 📈 Understanding the Metrics

### Three Core Signals

| Metric | What It Measures | When It's Negative |
|--------|-----------------|-------------------|
| **Tetrachoric Correlation** | Average correlation of item with all other items | Item measures something different from the rest |
| **Item Scalability (Zi)** | How well item fits the Mokken scale | Item doesn't scale with other items |
| **Item-Total Correlation** | Correlation between item and total score | High scorers fail this item (or vice versa) |

### Voting Schemes

The framework combines signals using three voting methods:

- **OR Vote**: Flag if **any** metric flags it (high recall, lower precision)
- **Majority Vote**: Flag if **≥2** metrics flag it (balanced)
- **AND Vote**: Flag if **all** metrics flag it (high precision, lower recall)

### Gaussian Rank Transform

Instead of raw thresholds, we convert each metric to percentile ranks, then to z-scores:

```python
ranks = df[metric].rank()
gaussian_rank = scipy.stats.norm.ppf(ranks / (n_items + 1))
flagged = gaussian_rank < -0.5  # Bottom ~31%
```

---

## 🗂️ Project Structure

```
fantastic-bugs/
├── src/                           # Core library
│   ├── __init__.py               # Package exports
│   ├── config.py                 # Dataset mappings, constants
│   ├── metrics.py                # Statistical calculations
│   │   ├── scalability_coefs()   # Mokken scalability
│   │   ├── calculate_tetrachoric()
│   │   ├── calculate_item_total_corr()
│   │   ├── calculate_prediction_variance()
│   │   └── calculate_fleiss_kappa_score()
│   ├── analyze.py                # Main pipeline
│   │   ├── analyze()             # Run all metrics
│   │   └── run_cli()             # Command-line interface
│   └── llm_judge.py              # LLM-based validation
│       ├── Batcher               # Parallel API calls
│       └── run_llm_judge()       # Main function
│
├── scripts/
│   ├── run_analysis.py           # CLI: statistical analysis
│   ├── generate_figures.py       # CLI: paper figures
│   ├── run_llm_judge.py          # CLI: LLM validation
│   └── data_preparation/         # Data building (rarely needed)
│
├── examples/                      # Example scripts
│   └── basic_analysis.py         # Step-by-step walkthrough
│
├── tests/                         # Unit tests (61+ tests)
│   ├── test_metrics.py           # Tests for all metrics
│   └── test_llm_judge.py         # Tests for LLM judge
│
├── pyproject.toml                # Modern Python packaging
├── requirements.txt              # Legacy dependencies
└── README.md                     # This file
```

---

## 🔧 API Reference

### `analyze(df)`

Run the full analysis pipeline on a response matrix.

```python
from src.analyze import analyze

results = analyze(df)
# Returns DataFrame with columns:
# - tetrachoric, scalability_coeff, item_total_corr (raw metrics)
# - tetrachoric_gr, scalability_coeff_gr, item_total_corr_gr (Gaussian ranks)
# - majority_vote, or_vote, and_vote (ensemble decisions)
# - Plus all original column metadata
```

**Parameters:**
- `df`: DataFrame with models as rows, items as columns (MultiIndex supported)

**Returns:**
- DataFrame with one row per item, containing all metrics and voting results

### `run_llm_judge(...)`

Run LLM-based validity judgment on benchmark questions.

```python
from src.llm_judge import run_llm_judge

results = run_llm_judge(
    dataset="gsm",              # Dataset name
    api_name="openai",          # API provider
    model_name="o1-2024-12-17", # Model to use
    num_prompts=None,           # Limit prompts (None = all)
    num_workers=64,             # Parallel workers
    output_dir="result",        # Output directory
)
```

**Returns:**
- DataFrame with columns: `pred` (0/1), `invalid_category`, `short_reasoning`

### Individual Metrics

```python
from src.metrics import (
    scalability_coefs,
    calculate_tetrachoric,
    calculate_item_total_corr,
    calculate_prediction_variance,
    calculate_fleiss_kappa_score,
)

# Scalability coefficients (Mokken scaling)
result = scalability_coefs(data)  # Returns dict with Hi, Zi, H, Z, Hij, Zij

# Tetrachoric correlation (mean per item)
corrs = calculate_tetrachoric(data)  # Returns (n_items,) array

# Item-total correlation
corrs = calculate_item_total_corr(data)  # Returns list of floats

# Prediction variance
vars = calculate_prediction_variance(data)  # Returns (n_items,) array

# Fleiss' kappa
kappa = calculate_fleiss_kappa_score(data)  # Returns float
```

---

## 🐛 Troubleshooting

### Installation Issues

<details>
<summary><strong>❌ flash-attn installation fails</strong></summary>

`flash-attn` requires CUDA and specific PyTorch versions. Solutions:

1. **Skip it** (if you only need statistical analysis):
   ```bash
   pip install -e .  # Core only, no GPU dependencies
   ```

2. **Install matching version**:
   ```bash
   # Check your CUDA version
   nvcc --version
   
   # Install matching flash-attn from: https://github.com/Dao-AILab/flash-attention/releases
   pip install flash-attn --no-build-isolation
   ```
</details>

<details>
<summary><strong>❌ vLLM installation fails</strong></summary>

vLLM requires Linux + CUDA. On macOS or Windows:

1. **Skip it** (if you only need API-based LLM judge):
   ```bash
   pip install -e ".[llm]"  # LLM APIs only, no local inference
   ```

2. **Use Docker**:
   ```bash
   docker pull vllm/vllm-openai:latest
   ```
</details>

<details>
<summary><strong>❌ pyrelimri installation fails</strong></summary>

```bash
# Try installing from source
pip install git+https://github.com/joscani/pyrelimri.git
```
</details>

### Runtime Issues

<details>
<summary><strong>❌ "Insufficient complete cases" error</strong></summary>

Your dataset has too many missing values. Solutions:

1. Check your data for NaN values:
   ```python
   print(f"NaN count: {df.isna().sum().sum()}")
   print(f"NaN percentage: {df.isna().mean().mean() * 100:.1f}%")
   ```

2. The analysis requires at least 5 models with complete responses.
</details>

<details>
<summary><strong>❌ "OPENAI_API_KEY not found" error</strong></summary>

Set your API key:

```bash
# Option 1: Environment variable
export OPENAI_API_KEY="sk-..."

# Option 2: .env file
echo 'OPENAI_API_KEY=sk-...' > .env
```
</details>

<details>
<summary><strong>❌ Out of memory during analysis</strong></summary>

Reduce parallelism:

```bash
python scripts/run_analysis.py --dataset gsm --n_jobs 4  # Default is 64
```
</details>

### Data Issues

<details>
<summary><strong>❌ Dataset not downloading</strong></summary>

```python
# Manual download
from huggingface_hub import snapshot_download
folder = snapshot_download(
    repo_id="stair-lab/fantastic-bugs",
    repo_type="dataset",
    local_dir="./data"
)
print(f"Downloaded to: {folder}")
```
</details>

---

## 🔬 Reproducing Paper Results

### Main Experiments

```bash
# Statistical analysis on all benchmarks
for dataset in gsm mmlumath airbench thaiexam medqa; do
    python scripts/run_analysis.py --dataset $dataset
done

# Generate Figure 1 (Sensitivity curves)
python scripts/generate_figures.py --figure sensitivity --dataset gsm

# Generate Figure 2 (Ablations)
python scripts/run_analysis.py --dataset gsm --inspect testtaker_num
python scripts/run_analysis.py --dataset gsm --inspect creator_organization
python scripts/run_analysis.py --dataset gsm --inspect num_parameters

python scripts/generate_figures.py --figure testtaker_num --dataset gsm
python scripts/generate_figures.py --figure creator_org --dataset gsm
python scripts/generate_figures.py --figure num_params --dataset gsm
```

### LLM Judge Experiments

```bash
# Run LLM judge on GSM8K (requires API key)
python scripts/run_llm_judge.py --dataset gsm --api openai --model o1-2024-12-17
```

---

## 🧪 Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_metrics.py -v
```

---

## 📚 Citation

If you use this work, please cite:

```bibtex
@inproceedings{truong2025fantastic,
  title={Fantastic Bugs and Where to Find Them in AI Benchmarks},
  author={Truong, Sang and Tu, Yuheng and Hardy, Michael and Reuel, Anka and Tang, Zeyu and Burapacheep, Jirayu and Perera, Jonathan and Uwakwe, Chibuike and Domingue, Ben and Haber, Nick and Koyejo, Sanmi},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🔗 Links

- 📄 **Paper**: [arXiv:2511.16842](https://arxiv.org/abs/2511.16842)
- 📊 **Dataset**: [HuggingFace: stair-lab/fantastic-bugs](https://huggingface.co/datasets/stair-lab/fantastic-bugs)
- 💻 **Code**: [GitHub: sangttruong/fantastic-bugs](https://github.com/sangttruong/fantastic-bugs)

