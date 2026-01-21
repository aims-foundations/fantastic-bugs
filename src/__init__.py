"""
Fantastic Bugs: Detecting problematic items in AI benchmarks.

This package provides tools for identifying low-quality or invalid test items
in AI benchmark datasets using statistical metrics and LLM-based validation.
"""

__version__ = "1.0.0"

from src.config import GD2FILENAME, METRICS, BASELINES, VOTES, DISPLAY_NAME
from src.metrics import (
    scalability_coefs,
    calculate_tetrachoric,
    calculate_item_total_corr,
    calculate_prediction_variance,
    calculate_fleiss_kappa_score,
)
from src.analyze import analyze
from src.llm_judge import run_llm_judge, Batcher
