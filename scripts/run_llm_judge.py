#!/usr/bin/env python
"""
Command-line wrapper for running the LLM-based validity judge.

Usage:
    python scripts/run_llm_judge.py --dataset gsm --api openai --model o1-2024-12-17
    python scripts/run_llm_judge.py --dataset gsm --num-prompts 10  # Test with 10 prompts
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.llm_judge import run_cli

if __name__ == "__main__":
    run_cli()
