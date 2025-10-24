import os
import glob
import pandas as pd
from tueplots import bundles
import matplotlib.pyplot as plt
import sys
sys.path.append("..")
from constants import METRICS, DISPLAY_NAME

def precision_at_50(df, method, budget):
    ordered = df.sort_values(by=method, ascending=True)
    top50   = ordered.head(budget)
    return (top50['platinum_label'] == 0).sum() / budget

def load_all_seeds(dataset: str, budget: int):
    records = []
    pattern = os.path.join("../result", dataset, "inspect_creator_organization", f"{dataset}_org*_seed*.csv")
    for path in sorted(glob.glob(pattern)):
        fn = os.path.basename(path).removesuffix(".csv")
        # Right‑split into exactly 3 parts: [<dataset_part>, "org<N>", "seed<S>"]
        _, org_part, seed_part = fn.rsplit("_", 2)
        n_orgs = int(org_part.lstrip("org"))
        seed   = int(seed_part.lstrip("seed"))
        df = pd.read_csv(path)
        for method in METRICS + ['gr_mean']:
            prec = precision_at_50(df, method, budget)
            records.append({
                'n_orgs':      n_orgs,
                'seed':        seed,
                'method':      method,
                'precision50': prec
            })
    return pd.DataFrame(records)

if __name__ == "__main__":
    dataset = "gsm"
    budget  = 50

    all_df  = load_all_seeds(dataset, budget)
    summary = (
        all_df
        .groupby(['n_orgs', 'method'])['precision50']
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
        # plt.ylabel(f'Precision@{budget}',         fontsize=25)
        plt.xticks(sorted(summary['n_orgs'].unique()), fontsize=16)
        plt.yticks(fontsize=16)
        # plt.ylim(0,1)
        # plt.legend(fontsize=12)
        plt.tight_layout()
        out_png = os.path.join("../result", f"{dataset}_precision_vs_orgs.png")
        plt.savefig(out_png, dpi=300, bbox_inches="tight")