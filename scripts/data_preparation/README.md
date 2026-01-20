# Data Preparation Scripts

These scripts are used to prepare benchmark data for the Fantastic Bugs analysis.
They are rarely needed by end users since the processed data is available on HuggingFace.

## Data Source

The processed data is hosted at: `stair-lab/platinum_detect` on HuggingFace Hub

The main analysis scripts automatically download this data, so you typically don't need
to run these preparation scripts.

## Scripts

| Script | Purpose | Output |
|--------|---------|--------|
| `build_gsm.py` | Process GSM8K benchmark results | `lite_gsm_results_enhanced.pkl` |
| `build_airbench.py` | Process AIR Bench results | `air-bench_air-bench_2024_results.pkl` |
| `build_mmlu.py` | Process MMLU Math results | `mmlu_mmlu_results_enhanced.pkl` |
| `build_misc.py` | Process miscellaneous benchmarks | Various `.pkl` files |
| `gather_helm.py` | Gather HELM benchmark data | `lite_mmlu_results.pkl` |

## When to Use These Scripts

You only need these scripts if you want to:
1. Regenerate the benchmark data from scratch
2. Add a new benchmark dataset
3. Update the data with new model results

## Requirements

These scripts require:
- Access to the original benchmark data sources
- HuggingFace Hub credentials for uploading
- Specific data paths (hardcoded in scripts, may need adjustment)

## Data Flow

```
Raw benchmark data
       ↓
[build_*.py scripts]
       ↓
Pickle files (.pkl)
       ↓
Upload to HuggingFace Hub
       ↓
Downloaded by src/analyze.py
```
