import os
import pandas as pd
import sys
sys.path.append("..")
from constants import METRICS

dataset = "gsm"  # or your dataset name
csv_path = os.path.join("../result", dataset, f"{dataset}.csv")

df = pd.read_csv(csv_path)
df['flag'] = (df['platinum_label'] == 0).astype(int)
vote_cols = [c for c in df.columns if any(c.startswith(m + "_vote_thr_") for m in METRICS)]
thr_keys = sorted(
    {c.split("_vote_thr_")[1] for c in vote_cols},
    key=lambda x: float(x)
)
table = pd.DataFrame(index=METRICS, columns=thr_keys)

for m in METRICS:
    for thr in thr_keys:
        col = f"{m}_vote_thr_{thr}"
        # num2 = # flagged invalid by this metric at this thr
        num2 = int((df[col] == 0).sum())
        # num1 = # of those that are truly invalid
        num1 = int(((df[col] == 0) & (df['flag'] == 1)).sum())
        # table.at[m, thr] = f"{num1}/{num2}"
        table.at[m, thr] = f"{num1/88:.2f}/{num1/num2:.2f}"

print("Threshold Ablation: num_true_invalid_detected/num_flagged_invalid")
print(table.to_markdown())
