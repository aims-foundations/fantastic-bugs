import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.append("..")
from constants import GD2FILENAME
from huggingface_hub import snapshot_download
from matplotlib.colors import ListedColormap

folder = snapshot_download(repo_id="stair-lab/platinum_detect", repo_type="dataset",)
datasets = [k for k in GD2FILENAME if not k.startswith("syn")]

ds_models = {}
all_models = set()
for ds in datasets:
    df = pd.read_pickle(f"{folder}/{GD2FILENAME[ds]}.pkl")
    mods = set(df.index.unique())
    ds_models[ds] = mods
    all_models.update(mods)

all_models = sorted(all_models)
membership = pd.DataFrame(index=all_models, columns=datasets, data=False)
for ds in datasets:
    membership[ds] = membership.index.isin(ds_models[ds])
data = membership.T.astype(int)

cmap = ListedColormap(['white', 'blue'])
fig, ax = plt.subplots(
    figsize=(len(data.columns) * 0.15, len(data.index) * 0.3)
)
im = ax.imshow(
    data.values,
    aspect='auto',
    interpolation='nearest',
    cmap=cmap,
    vmin=0,
    vmax=1
)
ax.set_xticks(np.arange(len(data.columns)))
ax.set_xticklabels(data.columns, rotation=90, fontsize=6)
ax.set_yticks(np.arange(len(data.index)))
ax.set_yticklabels(data.index, fontsize=8)
ax.set_xlabel("Model")
ax.set_ylabel("Dataset")
plt.tight_layout()
plt.savefig("../result/model_dataset_membership.png", dpi=300, bbox_inches='tight')