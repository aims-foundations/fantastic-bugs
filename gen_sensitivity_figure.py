import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tueplots import bundles

METRICS = ['tetrachoric', 'scalability_coeff', 'item_total_corr', 'gr_mean'] # 'irt_discriminant'
# VOTES = ['majority_vote', 'or_vote', 'and_vote']
DISPLAY_NAME = {
    'tetrachoric': "Tetrachoric Correlation",
    'irt_discriminant': "IRT Discrimination",
    'scalability_coeff': "Item Scalability",
    'item_total_corr': "Reliability Metrics",
    'gr_mean': "Mean Gaussian Rank",
    'majority_vote': "Majority Vote",
    'or_vote': "OR Vote",
    'and_vote': "AND Vote",
}

if __name__ == "__main__":
    dataset = "gsm" # "gsm"
    path = os.path.join("result", f"{dataset}.csv")
    df = pd.read_csv(path)
    df['flag'] = (df['platinum_label'] == 0).astype(int)
    n_questions = len(df)
    total_bad = df['flag'].sum()

    with plt.rc_context(bundles.icml2024(usetex=True, family="serif")):
        plt.figure(figsize=(6, 6))
        for m in METRICS:
            sub   = df.sort_values(by=m)
            cum   = np.cumsum(sub['flag'])
            sens  = cum / total_bad
            x     = np.arange(1, n_questions + 1)
            plt.plot(x, sens, label=DISPLAY_NAME[m])
        # for v in VOTES:
        #     count   = df[v].sum()
        #     truepos = ((df[v] == 0) & (df['flag'] == 1)).sum()
        #     sens    = truepos / total_bad
        #     plt.plot([0, count, n_questions], [0, sens, 1], linestyle='-', label=DISPLAY_NAME[v])

        plt.xlabel('Number of Questions Inspected', fontsize=25)
        plt.ylabel('Sensitivity', fontsize=25)
        plt.tick_params(axis="both", labelsize=16)
        plt.legend(fontsize=16)
        plt.tight_layout()
        plt.savefig(f"result/{dataset}_sensitivity.png", dpi=300, bbox_inches='tight')
