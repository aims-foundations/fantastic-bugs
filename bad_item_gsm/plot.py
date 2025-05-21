import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tueplots import bundles

cii = pd.read_csv('cii.csv')
long_df = pd.read_csv('long.csv')
flags = long_df[['item', 'flag']]
flags = flags.drop_duplicates()
flags['flag'] = flags['flag']
total_flagged = flags['flag'].sum()

metric2display = {
    "a1_2": "IRT Discrimination",
    "cmean": "Tetrachoric Correlation",
    "Zi": "Item Scalability",
    "alpha_drop": "Reliability Metrics",
    "adj_depth": "Isolation Forest"
}

with plt.rc_context(bundles.icml2024(usetex=True, family="serif")):
    plt.figure(figsize=(6, 6))
    metrics = ["a1_2", "cmean", "Zi", "alpha_drop", "adj_depth"]
    cii_filtered = cii[cii['metric'].isin(metrics)].copy()
    cii_filtered = cii_filtered.merge(flags, on='item', how='left')
    
    for metric in metrics:
        temp = cii_filtered[cii_filtered['metric'] == metric].sort_values('rval')
        flags_vals = temp['flag'].values
        cum_flags = np.cumsum(flags_vals)
        sensitivity = cum_flags / total_flagged
        x = np.arange(1, len(flags_vals) + 1)
        plt.plot(x, sensitivity, label=metric2display[metric])

    # 5) Compute majority‐vote operating point
    vote_df = (
        cii_filtered
        .pivot_table(
            index="item",
            columns="metric",
            values="th5gr",
            aggfunc="first"
        )
        .reset_index()
    )
    ## invert
    # for m in metrics:
    #     vote_df[m] = 1 - vote_df[m]
    vote_df = vote_df.merge(flags, on="item", how="left")
    N = vote_df.shape[0]

    # 6) Majority Vote: flagged if ≥3 of 5 metrics vote 1
    vote_df["majority"] = (vote_df[metrics].sum(axis=1) >= 3).astype(int)
    n_majority = vote_df["majority"].sum()
    tp_majority = ((vote_df["majority"] == 1) & (vote_df["flag"] == 1)).sum()
    sens_majority = tp_majority / total_flagged
    xs_maj = [0, n_majority, N]
    ys_maj = [0, sens_majority, 1]
    plt.plot(xs_maj, ys_maj, linestyle='-', label="Majority Vote")

    # 7) OR Vote: flagged if ≥1 of 5 metrics vote 1
    vote_df["or_vote"] = (vote_df[metrics].sum(axis=1) >= 1).astype(int)
    n_or = vote_df["or_vote"].sum()
    tp_or = ((vote_df["or_vote"] == 1) & (vote_df["flag"] == 1)).sum()
    sens_or = tp_or / total_flagged
    xs_or = [0, n_or, N]
    ys_or = [0, sens_or, 1]
    plt.plot(xs_or, ys_or, linestyle='-', label="OR Vote")
    
    # 8) AND Vote: flagged only if all 5 metrics vote 1
    vote_df["and_vote"] = (vote_df[metrics].sum(axis=1) == len(metrics)).astype(int)
    n_and = vote_df["and_vote"].sum()
    tp_and = ((vote_df["and_vote"] == 1) & (vote_df["flag"] == 1)).sum()
    sens_and = tp_and / total_flagged
    xs_and = [0, n_and, N]
    ys_and = [0, sens_and, 1]
    plt.plot(xs_and, ys_and, linestyle='-', label="AND Vote")
    
    # 9) Plot platinum line from (0,0) to (219,1)
    # plt.plot([0, 219], [0, 1], linestyle='-', label="Platinum")

    plt.xlabel('Number of questions inspected', fontsize=25)
    plt.ylabel('Sensitivity', fontsize=25)
    plt.tick_params(axis="both", labelsize=16)
    plt.legend(fontsize=16)
    plt.tight_layout()
    plt.savefig(f"gsm_tools.png", dpi=300, bbox_inches="tight")
