import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
from tueplots import bundles
import sys
sys.path.append("..")
from constants import METRICS, DISPLAY_NAME

def precision_at_50(df, method, budget):
    ordered = df.sort_values(by=method, ascending=True)
    top50   = ordered.head(budget)
    return (top50['platinum_label'] == 0).sum() / budget

def load_all_release_dates(dataset: str, budget: int):
    records = []
    pattern = os.path.join(
        "../result", dataset, "inspect_release_date",
        f"{dataset}_before_*.csv"
    )
    for path in sorted(glob.glob(pattern)):
        fn = os.path.basename(path)
        date_str = fn.split("_before_")[1].split(".csv")[0]
        cutoff   = pd.to_datetime(date_str, format="%Y%m%d")
        df       = pd.read_csv(path)
        for method in METRICS + ['gr_mean']:
            prec = precision_at_50(df, method, budget)
            records.append({
                'cutoff_date':   cutoff,
                'method':        method,
                'precision50':   prec
            })
    return pd.DataFrame(records)

if __name__ == "__main__":
    dataset = "gsm"
    budget  = 50

    all_df  = load_all_release_dates(dataset, budget)
    summary = (
        all_df
        .groupby(['cutoff_date', 'method'])['precision50']
        .mean()
        .reset_index(name='mean')
    )

    with plt.rc_context(bundles.icml2024(usetex=True, family="serif")):
        plt.figure(figsize=(6, 6))
        for method, grp in summary.groupby('method'):
            grp = grp.sort_values('cutoff_date')
            plt.plot(
                grp['cutoff_date'],
                grp['mean'],
                '-o',
                label=DISPLAY_NAME[method]
            )

        plt.xlabel('Cutoff Release Date', fontsize=25)
        # plt.ylabel(f'Precision@{budget}',      fontsize=25)
        plt.tick_params(labelsize=16)
        plt.legend(fontsize=12)
        # plt.ylim(0, 1)
        plt.xticks(rotation=45)
        plt.tight_layout()

        out_png = f"../result/{dataset}_precision_vs_release_date.png"
        plt.savefig(out_png, dpi=300, bbox_inches="tight")
