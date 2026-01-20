#!/usr/bin/env python
"""
Unified figure generation script for the Fantastic Bugs paper.

Usage:
    python scripts/generate_figures.py --figure sensitivity --dataset gsm
    python scripts/generate_figures.py --figure testtaker_num --dataset gsm
    python scripts/generate_figures.py --figure creator_org --dataset gsm
    python scripts/generate_figures.py --figure num_params --dataset gsm
"""

import os
import sys
import glob
import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tueplots import bundles

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import METRICS, DISPLAY_NAME, VOTES, BASELINES


def precision_at_k(df, method, budget):
    """Calculate precision at k for a given method."""
    ordered = df.sort_values(by=method, ascending=True)
    top_k = ordered.head(budget)
    return (top_k['platinum_label'] == 0).sum() / budget


def generate_sensitivity_figure(dataset: str, result_dir: Path):
    """Generate Figure 1(a) - Sensitivity analysis."""
    path = result_dir / dataset / f"{dataset}.csv"
    df = pd.read_csv(path)
    df['flag'] = (df['platinum_label'] == 0).astype(int)
    n_questions = len(df)
    total_bad = df['flag'].sum()

    with plt.rc_context(bundles.icml2024(usetex=True, family="serif")):
        plt.figure(figsize=(6, 6))

        # Plot metrics
        metrics_to_plot = list(METRICS) + BASELINES + ["gr_mean"]
        for m in metrics_to_plot:
            sub = df.sort_values(by=m)
            cum = np.cumsum(sub['flag'])
            sens = cum / total_bad
            x = np.arange(1, n_questions + 1)
            plt.plot(x, sens, label=DISPLAY_NAME[m])

        # Plot voting schemes
        for v in VOTES:
            count = df[v].sum()
            truepos = ((df[v] == 0) & (df['flag'] == 1)).sum()
            sens = truepos / total_bad
            plt.plot([0, count, n_questions], [0, sens, 1], linestyle='-', label=DISPLAY_NAME[v])

        plt.xlabel('Number of Questions Inspected', fontsize=25)
        plt.ylabel('Sensitivity', fontsize=25)
        plt.tick_params(axis="both", labelsize=16)
        plt.legend(fontsize=16)
        plt.tight_layout()

        out_path = result_dir / f"{dataset}_sensitivity.png"
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {out_path}")


def generate_testtaker_num_figure(dataset: str, result_dir: Path, budget: int = 50):
    """Generate Figure 2(a) - Test-taker number sensitivity."""
    records = []
    pattern = result_dir / dataset / "inspect_testtaker_num" / f"{dataset}_*_seed*.csv"

    for path in sorted(glob.glob(str(pattern))):
        fn = os.path.basename(path)
        base = fn.replace(".csv", "")
        parts = base.split("_")
        n_takers = int(parts[-2])
        seed = int(parts[-1].lstrip("seed"))

        df = pd.read_csv(path)
        for method in METRICS + ['gr_mean']:
            prec = precision_at_k(df, method, budget)
            records.append({
                'n_takers': n_takers,
                'seed': seed,
                'method': method,
                'precision': prec
            })

    all_df = pd.DataFrame(records)
    summary = (
        all_df
        .groupby(['n_takers', 'method'])['precision']
        .agg(mean='mean', std='std')
        .reset_index()
    )

    with plt.rc_context(bundles.icml2024(usetex=True, family="serif")):
        plt.figure(figsize=(6, 6))
        for method, grp in summary.groupby('method'):
            grp = grp.sort_values('n_takers')
            plt.errorbar(
                grp['n_takers'],
                grp['mean'],
                yerr=grp['std'],
                marker='o',
                capsize=3,
                label=DISPLAY_NAME[method]
            )
        plt.xlabel('Number of Test Takers', fontsize=25)
        plt.ylabel(f'Precision@{budget}', fontsize=25)
        plt.tick_params(labelsize=16)
        plt.tight_layout()

        out_path = result_dir / f"{dataset}_precision_vs_takers.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {out_path}")


def generate_creator_org_figure(dataset: str, result_dir: Path, budget: int = 50):
    """Generate Figure 2(b) - Creator organization sensitivity."""
    records = []
    pattern = result_dir / dataset / "inspect_creator_organization" / f"{dataset}_org*_seed*.csv"

    for path in sorted(glob.glob(str(pattern))):
        fn = os.path.basename(path).replace(".csv", "")
        _, org_part, seed_part = fn.rsplit("_", 2)
        n_orgs = int(org_part.lstrip("org"))
        seed = int(seed_part.lstrip("seed"))

        df = pd.read_csv(path)
        for method in METRICS + ['gr_mean']:
            prec = precision_at_k(df, method, budget)
            records.append({
                'n_orgs': n_orgs,
                'seed': seed,
                'method': method,
                'precision': prec
            })

    all_df = pd.DataFrame(records)
    summary = (
        all_df
        .groupby(['n_orgs', 'method'])['precision']
        .agg(mean='mean', std='std')
        .reset_index()
    )

    with plt.rc_context(bundles.icml2024(usetex=True, family="serif")):
        plt.figure(figsize=(6, 6))
        for method, grp in summary.groupby('method'):
            grp = grp.sort_values('n_orgs')
            plt.errorbar(
                grp['n_orgs'],
                grp['mean'],
                yerr=grp['std'],
                fmt='-o',
                capsize=3,
                label=DISPLAY_NAME.get(method, method)
            )
        plt.xlabel('Number of Organizations', fontsize=25)
        plt.xticks(sorted(summary['n_orgs'].unique()), fontsize=16)
        plt.yticks(fontsize=16)
        plt.tight_layout()

        out_path = result_dir / f"{dataset}_precision_vs_orgs.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {out_path}")


def generate_num_params_figure(dataset: str, result_dir: Path, budget: int = 50):
    """Generate Figure 2(c) - Model parameter count sensitivity."""
    records = []
    pattern = result_dir / dataset / "inspect_num_parameters" / f"{dataset}_below_*.csv"

    paths = sorted(
        glob.glob(str(pattern)),
        key=lambda p: int(os.path.basename(p).split("_below_")[1].split(".csv")[0])
    )

    for path in paths:
        fn = os.path.basename(path)
        cutoff = int(fn.split("_below_")[1].split(".csv")[0])
        df = pd.read_csv(path)

        for method in METRICS + ['gr_mean']:
            prec = precision_at_k(df, method, budget)
            records.append({
                'cutoff_size': cutoff,
                'method': method,
                'precision': prec
            })

    all_df = pd.DataFrame(records)
    summary = (
        all_df
        .groupby(['cutoff_size', 'method'])['precision']
        .mean()
        .reset_index(name='mean')
    )

    with plt.rc_context(bundles.icml2024(usetex=True, family="serif")):
        plt.figure(figsize=(6, 6))
        for method, grp in summary.groupby('method'):
            grp = grp.sort_values('cutoff_size')
            plt.plot(
                grp['cutoff_size'],
                grp['mean'],
                '-o',
                label=DISPLAY_NAME[method]
            )

        plt.xlabel('Cutoff Model Size', fontsize=25)
        plt.tick_params(labelsize=16)
        plt.xscale('log')
        plt.xticks(rotation=45)
        plt.tight_layout()

        out_path = result_dir / f"{dataset}_precision_vs_num_parameters.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate figures for the Fantastic Bugs paper"
    )
    parser.add_argument(
        "--figure", "-f",
        type=str,
        required=True,
        choices=["sensitivity", "testtaker_num", "creator_org", "num_params"],
        help="Which figure to generate"
    )
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default="gsm",
        help="Dataset name"
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=50,
        help="Budget for precision@k calculation"
    )
    args = parser.parse_args()

    result_dir = project_root / "result"

    if args.figure == "sensitivity":
        generate_sensitivity_figure(args.dataset, result_dir)
    elif args.figure == "testtaker_num":
        generate_testtaker_num_figure(args.dataset, result_dir, args.budget)
    elif args.figure == "creator_org":
        generate_creator_org_figure(args.dataset, result_dir, args.budget)
    elif args.figure == "num_params":
        generate_num_params_figure(args.dataset, result_dir, args.budget)


if __name__ == "__main__":
    main()
