"""
Fantastic Bugs: Detecting problematic items in AI benchmarks.

This package provides tools for identifying low-quality or invalid test items
in AI benchmark datasets using statistical metrics and LLM-based validation.
"""

__version__ = "1.0.0"

__all__ = [
    # Config
    "GD2FILENAME", "METRICS", "BASELINES", "VOTES", "DISPLAY_NAME",
    # Metrics
    "scalability_coefs", "calculate_tetrachoric", "calculate_item_total_corr",
    "calculate_prediction_variance", "calculate_fleiss_kappa_score",
    # Analysis
    "analyze",
    # LLM Judge (optional)
    "run_llm_judge", "Batcher",
]

# Core functionality (always available)
from src.config import GD2FILENAME, METRICS, BASELINES, VOTES, DISPLAY_NAME
from src.metrics import (
    scalability_coefs,
    calculate_tetrachoric,
    calculate_item_total_corr,
    calculate_prediction_variance,
    calculate_fleiss_kappa_score,
)
from src.analyze import analyze

# LLM Judge (optional - requires 'llm' extras)
# Import lazily to avoid breaking when openai/anthropic are not installed
try:
    from src.llm_judge import run_llm_judge, Batcher
except ImportError:
    # LLM dependencies not installed - provide helpful placeholders
    def run_llm_judge(*args, **kwargs):
        raise ImportError(
            "LLM Judge requires additional dependencies. "
            "Install with: pip install -e '.[llm]'"
        )
    
    class Batcher:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "Batcher requires additional dependencies. "
                "Install with: pip install -e '.[llm]'"
            )
