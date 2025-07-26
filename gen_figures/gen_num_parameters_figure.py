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

def load_all_num_parameters(dataset: str, budget: int):
    records = []
    pattern = os.path.join(
        "../result", dataset, "inspect_num_parameters",
        f"{dataset}_below_*.csv"
    )
    for path in sorted(glob.glob(pattern), key=lambda p: int(os.path.basename(p).split("_below_")[1].split(".csv")[0])):
        fn       = os.path.basename(path)
        cutoff   = int(fn.split("_below_")[1].split(".csv")[0])
        df       = pd.read_csv(path)
        for method in METRICS + VOTES:
            prec = precision_at_50(df, method, budget)
            records.append({
                'cutoff_size':    cutoff,
                'method':         method,
                'precision50':    prec
            })
    return pd.DataFrame(records)

if __name__ == "__main__":
    dataset = "gsm"
    budget  = 50

    all_df  = load_all_num_parameters(dataset, budget)
    summary = (
        all_df
        .groupby(['cutoff_size', 'method'])['precision50']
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
        plt.ylabel(f'Precision@{budget}',             fontsize=25)
        plt.tick_params(labelsize=16)
        plt.legend(fontsize=12)
        plt.ylim(0, 1)
        plt.xscale('log')            # often parameter counts span orders of magnitude
        plt.xticks(rotation=45)
        plt.tight_layout()

        out_png = f"../result/{dataset}_precision_vs_num_parameters.png"
        plt.savefig(out_png, dpi=300, bbox_inches="tight")
