import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
from tueplots import bundles
import sys
sys.path.append("..")
from constants import METRICS, DISPLAY_NAME, VOTES

def precision_at_50(df, method, budget):
    ordered = df.sort_values(by=method, ascending=True)
    top50   = ordered.head(budget)
    return (top50['platinum_label'] == 0).sum() / budget

def load_all_seeds(dataset: str, budget: int, n_seeds: int = 10):
    records = []
    pattern = os.path.join("../result", dataset, f"{dataset}_*_seed*.csv")
    for path in sorted(glob.glob(pattern)):
        fn = os.path.basename(path)
        base, _ = fn.split(".csv") # e.g. "syn_testtaker_num_30_seed7"
        parts = base.split("_")
        n_takers = int(parts[-2])      # the penultimate part
        seed     = int(parts[-1].lstrip("seed"))
        
        df = pd.read_csv(path)
        for method in METRICS + VOTES:
            prec = precision_at_50(df, method, budget)
            records.append({
                'n_takers':   n_takers,
                'seed':       seed,
                'method':     method,
                'precision50': prec
            })
    return pd.DataFrame(records)

if __name__ == "__main__":
    dataset = "gsm" # "syn_testtaker_num"
    budget  = 50

    all_df  = load_all_seeds(dataset, budget)
    summary = (
        all_df
        .groupby(['n_takers', 'method'])['precision50']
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
        plt.ylabel(f'Precision@{budget}',      fontsize=25)
        plt.tick_params(labelsize=16)
        plt.legend(fontsize=12)
        plt.ylim(0, 1)
        plt.tight_layout()
        out_png = f"../result/{dataset}_precision_vs_takers_seed_variance.png"
        plt.savefig(out_png, dpi=300, bbox_inches="tight")