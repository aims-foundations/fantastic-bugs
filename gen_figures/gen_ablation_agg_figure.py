import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tueplots import bundles

dataset = "gsm"
csv_path = os.path.join("../result", dataset, f"{dataset}.csv")

df = pd.read_csv(csv_path)
df['flag'] = (df['platinum_label'] == 0).astype(int)
n_questions = len(df)
total_bad  = df['flag'].sum()
gr_cols = [c for c in df.columns if c.startswith("gr_mean_")]

with plt.rc_context(bundles.icml2024(usetex=True, family="serif")):
    plt.figure(figsize=(6, 6))
    x = np.arange(1, n_questions + 1)

    for col in gr_cols:
        sub  = df.sort_values(by=col)
        cum  = np.cumsum(sub['flag'])
        sens = cum / total_bad
        # use DISPLAY_NAME if single metric, else use the column name
        label = col.replace("gr_mean_", "")
        plt.plot(x, sens, label=label)

    plt.xlabel('Number of Questions Inspected', fontsize=25)
    plt.ylabel('Sensitivity', fontsize=25)
    plt.tick_params(axis="both", labelsize=16)
    plt.legend(fontsize=16)
    plt.tight_layout()
    out_path = os.path.join("../result", f"{dataset}_ablation_agg_sensitivity.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
