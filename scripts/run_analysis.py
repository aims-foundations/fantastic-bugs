#!/usr/bin/env python
"""
Command-line wrapper for running the analysis pipeline.

Usage:
    python scripts/run_analysis.py --dataset gsm
    python scripts/run_analysis.py --dataset gsm --inspect testtaker_num
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.analyze import run_cli

if __name__ == "__main__":
    run_cli()
