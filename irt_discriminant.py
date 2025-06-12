global_dataset = "mmlumath"

# configs
label_flag = True if global_dataset in ["gsm", "mmlumath"] else False
gd2filename = {
    "gsm": "lite_gsm_results_enhanced", # (90, 997)
    "mmlumath": "mmlu_mmlu_results_enhanced", # (79, 271)
    "airbench": "air-bench_air-bench_2024_results", # (41, 5693)
    "thaiexam": "thaiexam_thai_exam_results", # (40, 560)
    "medqa": "lite_med_qa_results", # (91, 998)
    "legalbench": "lite_legalbench_results", # (91, 1997)
    "wikifact": "classic_wikifact_results", # (67, 5512)
    "openbookqa": "lite_commonsense_results", # (91, 500)
    "boolq": "classic_boolq_results", # (67, 3316)
    "bbq": "classic_bbq_results", # (42, 1000)
    "mmluclinical": "mmlu_mmlu_clinical_knowledge_results", # (79, 252)
    "mmlumedicine": "mmlu_mmluprofessional_medicine_results", # (79, 261)
}
from huggingface_hub import snapshot_download
import pandas as pd
import numpy as np

folder = snapshot_download(
    repo_id="stair-lab/platinum_detect",
    repo_type="dataset",
    local_dir="./hf_cache"
)
df_init = pd.read_pickle(f"{folder}/{gd2filename[global_dataset]}.pkl")
data = df_init.values
print("Shape:", df_init.shape)

print("Row-index name:", df_init.index.name)
print(df_init.index[:5])

for lvl, name in enumerate(df_init.columns.names):
    vals = df_init.columns.get_level_values(lvl).unique()[:5]
    print(f"Level {lvl+1} – `{name}`: sample values → {list(vals)}")

print("Entries values", np.unique(df_init.values))

if label_flag:
    n_bad_total = (df_init.columns.get_level_values('platinum_label') == 0).sum()
    print(f"Number of problematic items: {n_bad_total}")

import torch
from torch.distributions import Bernoulli
from torch.optim import LBFGS
from tqdm import tqdm
n_test_takers, n_items = data.shape
device = "cuda:7"
data = torch.tensor(data, device=device)
def trainer(parameters, optim, closure, verbose=True):
    pbar = tqdm(range(100)) if verbose else range(100)
    for iteration in pbar:
        if iteration > 0:
            # Clone each tensor individually for previous state
            previous_parameters = [p.clone() for p in parameters]
            previous_loss = loss.clone()
        
        loss = optim.step(closure)
        
        if iteration > 0:
            d_loss = (previous_loss - loss).item()
            d_parameters = sum(
                torch.norm(prev - curr, p=2).item()
                for prev, curr in zip(previous_parameters, parameters)
            )
            grad_norm = sum(torch.norm(p.grad, p=2).item() for p in parameters if p.grad is not None)
            if verbose:
                pbar.set_postfix({"grad_norm": grad_norm, "d_parameter": d_parameters, "d_loss": d_loss})
            
            if d_loss < 1e-5 and d_parameters < 1e-5 and grad_norm < 1e-5:
                break
    return parameters

z = torch.zeros(n_items, requires_grad=True, device=device)
a = torch.ones(n_items, requires_grad=True, device=device)
optim = torch.optim.LBFGS([z, a], lr=0.1, max_iter=20, history_size=10, line_search_fn="strong_wolfe")
thetas = torch.randn(150, n_test_takers, device=device)

def closure():
    optim.zero_grad()
    probs = torch.sigmoid((thetas[:, :, None] + z[None, None, :])*a[None, None, :])
    loss = -(Bernoulli(probs=probs).log_prob(data)).mean() + 0.01*(a - 1).pow(2).mean()
    loss.backward()
    return loss

z, a = trainer([z, a], optim, closure)
z = z.detach()
a = a.detach()

print(a)