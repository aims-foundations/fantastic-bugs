import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tueplots import bundles
import argparse
import sys
sys.path.append("..")
from constants import METRICS, DISPLAY_NAME, VOTES, BASELINES

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--global_dataset", type=str, default="gsm")
    args = parser.parse_args()
    dataset = args.global_dataset
    
    path = os.path.join("../result", dataset, f"{dataset}.csv")
    df = pd.read_csv(path)
    df['flag'] = (df['platinum_label'] == 0).astype(int)
    n_questions = len(df)
    total_bad = df['flag'].sum()

    with plt.rc_context(bundles.icml2024(usetex=True, family="serif")):
        plt.figure(figsize=(6, 6))
        metrics_to_plot = list(METRICS)
        if dataset == "gsm":
            metrics_to_plot += BASELINES + ["gr_mean"]
        for m in metrics_to_plot:
            sub   = df.sort_values(by=m)
            cum   = np.cumsum(sub['flag'])
            sens  = cum / total_bad
            x     = np.arange(1, n_questions + 1)
            plt.plot(x, sens, label=DISPLAY_NAME[m])
        if dataset == "gsm":
            for v in VOTES:
                count   = df[v].sum()
                truepos = ((df[v] == 0) & (df['flag'] == 1)).sum()
                sens    = truepos / total_bad
                plt.plot([0, count, n_questions], [0, sens, 1], linestyle='-', label=DISPLAY_NAME[v])

        plt.xlabel('Number of Questions Inspected', fontsize=25)
        plt.ylabel('Sensitivity', fontsize=25)
        plt.tick_params(axis="both", labelsize=16)
        plt.legend(fontsize=16)
        plt.tight_layout()
        plt.savefig(f"../result/{dataset}_sensitivity.png", dpi=300, bbox_inches='tight')
