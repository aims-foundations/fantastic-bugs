import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
from tueplots import bundles

def precision_at_50(df, method, budget):
    ordered = df.sort_values(by=method, ascending=True)
    top50   = ordered.head(budget)
    return (top50['platinum_label'] == 0).sum() / budget

METRICS = ['tetrachoric', 'irt_discriminant', 'scalability_coeff', 'item_total_corr']
VOTES = ['majority_vote', 'or_vote', 'and_vote']
DISPLAY_NAME = {
    'tetrachoric': "Tetrachoric Correlation",
    'irt_discriminant': "IRT Discrimination",
    'scalability_coeff': "Item Scalability",
    'item_total_corr': "Reliability Metrics",
    'majority_vote': "Majority Vote",
    'or_vote': "OR Vote",
    'and_vote': "AND Vote",
}

if __name__ == "__main__":
    dataset = "syn_testtaker_num" # "gsm"
    budget = 50
    records = []
    for path in sorted(glob.glob(f"result/{dataset}_*.csv")):
        n_takers = int(path.rsplit("_", 1)[1].split(".csv")[0])
        df       = pd.read_csv(path)
        
        # continuous‐metric methods: sort descending → invalid (low) at top
        for method in (METRICS+VOTES):
            prec = precision_at_50(df, method, budget)
            records.append({
                'n_takers':   n_takers,
                'method':     method,
                'precision50': prec
            })

    plot_df = pd.DataFrame(records)
    with plt.rc_context(bundles.icml2024(usetex=True, family="serif")):
        plt.figure(figsize=(6, 6))
        for method, grp in plot_df.groupby('method'):
            grp = grp.sort_values('n_takers')
            plt.plot(
                grp['n_takers'],
                grp['precision50'],
                marker='o',
                label=DISPLAY_NAME[method]
            )
        plt.xlabel('Number of Test Takers', fontsize=25)
        plt.ylabel(f'Precision@{budget}',      fontsize=25)
        plt.tick_params(labelsize=16)
        plt.legend(fontsize=12)
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig(f"result/{dataset}_precision_vs_takers.png", dpi=300, bbox_inches="tight")
        plt.show()
