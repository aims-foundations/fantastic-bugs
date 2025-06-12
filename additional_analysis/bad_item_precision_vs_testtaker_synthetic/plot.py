import pandas as pd
import numpy as np
import glob, re
import matplotlib.pyplot as plt
from tueplots import bundles

metric2display = {
    "a1_2": "IRT Discrimination",
    "cmean": "Tetrachoric Correlation",
    "Zi": "Item Scalability",
    "alpha_drop": "Reliability Metrics",
    "adj_depth": "Isolation Forest",
    "and": "AND Vote",
    "or": "OR Vote",
    "majority": "Majority Vote",
}

budget = 50

def precision_at_50(vote_df, method):
    # 1) sort items by the binary vote score (1 → flagged first, then 0)
    ordered = vote_df.sort_values(by=method, ascending=False)
    
    # 2) take the top-50 inspected items
    top50 = ordered.iloc[:budget]
    tp50 = top50['flag'].sum()
    
    # 3) compute precision@50
    return tp50 / budget

# 1) load flags once
long_df = pd.read_csv('long.csv')
flags = long_df[['item', 'flag']].drop_duplicates().set_index('item')['flag']

# 2) list all cii files
files = glob.glob('cii_*_models.csv')

# 3) define metrics and aggregations
metrics = ["a1_2", "cmean", "Zi", "alpha_drop", "adj_depth"]
agg_methods = {
    "majority": lambda df: (df[metrics].sum(axis=1) >= 3).astype(int),
    "or":       lambda df: (df[metrics].sum(axis=1) >= 1).astype(int),
    "and":      lambda df: (df[metrics].sum(axis=1) == 5).astype(int),
}

records = []

for fn in files:
    # extract number of models
    m = re.search(r'cii_(\d+)_models\.csv', fn)
    n_models = int(m.group(1))
    
    cii = pd.read_csv(fn)
    cii = cii.merge(flags.rename('flag'), left_on='item', right_index=True)
    
    # 4a) individual metrics
    for metric in metrics:
        sub = (
            cii[cii.metric == metric]
            .sort_values('rval')
            .head(budget)
        )
        prec50 = sub['flag'].sum() / budget
        records.append({
            'n_models': n_models,
            'method': metric,
            'precision50': prec50
        })
    
    # 4b) aggregations via th5gr
    vote = (
        cii
        .pivot_table(
            index='item',
            columns='metric',
            values='th5gr',
            aggfunc='first'
        )
        .rename_axis(columns=None)
    )
    vote = 1 - vote
    vote['flag'] = flags.reindex(vote.index)
    
    for name, rule in agg_methods.items():
        vote[name] = rule(vote)          # 1/0 flags per item
        precision50 = precision_at_50(vote, name)
        records.append({
            'n_models': n_models,
            'method': name,
            'precision50': precision50
        })

# 5) assemble & plot
df = pd.DataFrame(records)

with plt.rc_context(bundles.icml2024(usetex=True, family="serif")):
    plt.figure(figsize=(6, 6))
    for method, grp in df.groupby('method'):
        grp = grp.sort_values('n_models')
        plt.plot(
            grp['n_models'],
            grp['precision50'],
            marker='o',
            label=metric2display[method]
        )
    plt.xlabel('Number of LLMs', fontsize=25)
    plt.ylabel(f'Precision@{budget}', fontsize=25)
    plt.tick_params(labelsize=16)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.ylim(0, 1)
    plt.savefig(f"precision_vs_testtaker.png", dpi=300, bbox_inches="tight")
