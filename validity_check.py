import argparse
import os
from huggingface_hub import snapshot_download
import pandas as pd
import numpy as np
from pyrelimri.tetrachoric_correlation import tetrachoric_corr
from tqdm import tqdm
import torch
from torch.distributions import Bernoulli
from typing import Any, Union, Dict
import scipy.stats as stats
from pathlib import Path
from constants import GD2FILENAME, METRICS
from joblib import Parallel, delayed
import itertools

def calculate_tetrachoric(data):
    n_questions = data.shape[1]
    corr_matrix = np.zeros((n_questions, n_questions))
    for i in tqdm(range(n_questions)):
        for j in range(i, n_questions):
            r = tetrachoric_corr(data[:, i], data[:, j])
            corr_matrix[i, j] = corr_matrix[j, i] = r
    return np.nanmean(corr_matrix, axis=1)

def trainer(parameters, optim, closure):
    pbar = tqdm(range(100))
    for iteration in pbar:
        if iteration > 0:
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
            pbar.set_postfix({"grad_norm": grad_norm, "d_parameter": d_parameters, "d_loss": d_loss})
            if d_loss < 1e-5 and d_parameters < 1e-5 and grad_norm < 1e-5:
                break
    return parameters

def calculate_2pl_irt_discriminant(data):
    n_test_takers, n_questions = data.shape
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_tensor = torch.tensor(data, dtype=torch.float64, device=device)
    z = torch.zeros(n_questions, requires_grad=True, device=device)
    a = torch.ones(n_questions, requires_grad=True, device=device)
    optim = torch.optim.LBFGS([z, a], lr=0.1, max_iter=20, history_size=10, line_search_fn="strong_wolfe")
    thetas = torch.randn(150, n_test_takers, device=device)
    def closure():
        optim.zero_grad()
        probs = torch.sigmoid((thetas[:, :, None] + z[None, None, :])*a[None, None, :])
        loss = -(Bernoulli(probs=probs).log_prob(data_tensor)).mean() + 0.01*(a - 1).pow(2).mean()
        loss.backward()
        return loss
    z, a = trainer([z, a], optim, closure)
    return a.detach().cpu().numpy()

def scalability_coefs(X: Union[np.ndarray, pd.DataFrame]) -> Dict[str, Any]:
    """
    Author: Michael Hardy

    Compute item-level scalability coefficients (Hi and Zi) using simplified approach,
    which does not include standard errors or confidence intervals.
    (Loevinger, 1948; Mokken, 1971; Molenaar and Sijtsma, 2000; Sijtsma and Molenaar, 2002)

    This function computes:
    - Hi: Item-level H coefficients (scalability of each item with rest of scale)
    - Zi: Item-level Z-scores (standardized Hi coefficients)
    - H: Overall scale H coefficient (scalar)
    - Z: Overall scale Z-score (scalar)
    - Hij: Item-pair H coefficients (matrix of shape (n_items, n_items))
    - Zij: Item-pair Z-scores (matrix of shape (n_items, n_items))

    Parameters
    ----------
    X : array-like of shape (n_subjects, n_items)
        Data matrix containing item responses. Should be integer-valued.
        Missing values are handled by listwise deletion.

    Returns
    -------
    dict
        Dictionary containing:
        - 'Hi': Item-level H coefficients (array of length n_items)
        - 'Zi': Item-level Z-scores (array of length n_items)
        - 'H': Overall scale H coefficient (scalar)
        - 'Z': Overall scale Z-score (scalar)
        - 'Hij': Item-pair H coefficients (matrix of shape (n_items, n_items))
        - 'Zij': Item-pair Z-scores (matrix of shape (n_items, n_items))

    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.randint(0, 4, (100, 5))
    >>> result = scalability_simple(X)
    >>> print(f"Item coefficients: {result['Hi']}")
    >>> print(f"Overall coefficient: {result['H']:.3f}")
    """
    # Convert input to numpy array
    if isinstance(X, pd.DataFrame):
        X = X.values
    X = np.asarray(X, dtype=float)

    # # Handle missing data with listwise deletion
    # if np.any(np.isnan(X)):
    #     complete_cases = ~np.any(np.isnan(X), axis=1)
    #     X = X[complete_cases]
    #     if X.shape[0] < 5:
    #         raise ValueError("Insufficient complete cases after removing missing data")

    # Convert to integers
    X = X.astype(int)

    # Validate input
    if X.ndim != 2:
        raise ValueError("X must be a 2D array")
    if X.shape[1] < 2:
        raise ValueError("X must have at least 2 items")
    if X.shape[0] < 5:
        raise ValueError("X must have at least 5 subjects")

    # # Check for zero variance, handle with listwise deletion
    # var0 = np.var(X, axis=0) == 0
    # if np.any(var0):
    #     X = X[:, ~var0]
    #     if X.shape[0] < 5:
    #         raise ValueError("Insufficient complete cases after removing zero variance items")
        
    n_subjects, n_items = X.shape

    # Compute H scaling (Loevinger, 1948; Mokken, 1971) using simple method
    # Compute covariance matrices
    S = np.cov(X, rowvar=False)  # Item covariance matrix
    X_sorted = np.sort(X, axis=0)  # Sort each item independently
    Smax = np.cov(X_sorted, rowvar=False)  # Maximum possible covariance

    # Compute Hij matrix (item-pair coefficients)
    Hij = S / Smax
    np.fill_diagonal(Hij, 0)  # Zero out diagonal

    # Compute Hi coefficients (item-level)
    S_offdiag = S.copy()
    Smax_offdiag = Smax.copy()
    np.fill_diagonal(S_offdiag, 0)
    np.fill_diagonal(Smax_offdiag, 0)

    ## for future reference:
    Hij = np.divide(S_offdiag, Smax_offdiag,
                   out=np.zeros_like(S_offdiag), where=Smax_offdiag != 0)
    Hi = np.sum(Hij, axis=1)

    # Compute overall H coefficient
    H = np.sum(S_offdiag) / np.sum(Smax_offdiag)

    # Compute Z-standardized scaling using simple method
    # (Mokken, 1971; Molenaar and Sijtsma, 2000; Sijtsma and Molenaar, 2002)
    # Only appropriate for testing lowerbound = 0.
    var_vec = np.var(X, axis=0, ddof=1)  # Item variances, unweighted and unbiased
    Sij = np.outer(var_vec, var_vec)  # Outer product of variances

    # Item-pair Z-standardized scaling coefficients
    Zij = np.divide(S * np.sqrt(n_subjects - 1), np.sqrt(Sij),
                   out=np.zeros_like(S_offdiag), where=Sij != 0)
    np.fill_diagonal(Zij, 0)  # Zero diagonal

    # Item-level Z-standardized scaling
    Sij_for_z = Sij.copy()
    np.fill_diagonal(Sij_for_z, 0)

    Zi = np.divide(np.sum(S_offdiag, axis=1) * np.sqrt(n_subjects - 1),
                  np.sqrt(np.sum(Sij_for_z, axis=1)),
                  out=np.zeros(n_items), where=np.sum(Sij_for_z, axis=1) != 0)

    # Overall Z-standardized scaling (divided by 2 because the matrix is symmetric, I think)
    sum_S = np.sum(S_offdiag) / 2.0
    sum_Sij = np.sum(Sij_for_z) / 2.0
    Z = (sum_S * np.sqrt(n_subjects - 1)) / np.sqrt(sum_Sij) if sum_Sij != 0 else 0.0

    return {
        'Hi': Hi,
        'Zi': Zi,
        'H': H,
        'Z': Z,
        'Hij': Hij,
        'Zij': Zij
    }

def calculate_scalability_coeff(data):
    scalability_coeff_results = scalability_coefs(data)
    return scalability_coeff_results["Zij"].mean(0)

def calculate_item_total_corr(X):
    total = X.sum(axis=1)
    Xc = X - X.mean(axis=0)
    Tc = total - total.mean()
    numer = (Xc * Tc[:, None]).sum(axis=0)
    denom = np.sqrt((Xc**2).sum(axis=0) * (Tc**2).sum())
    raw_r = numer / denom
    return raw_r.tolist()

def main(df, ablation=False):
    data = df.values
    
    # Drop any rows with missing values
    row_mask = ~np.any(np.isnan(data), axis=1)
    if not row_mask.all():
        df = df.iloc[row_mask].reset_index(drop=True)
        data = df.values
        if data.shape[0] < 5:
            raise ValueError("Insufficient complete cases after removing missing data")
    # Drop any zero-variance columns
    var0 = np.var(data, axis=0) == 0
    if var0.any():
        df = df.iloc[:, ~var0]
        df = df.reset_index(drop=True)
        data = df.values
        if data.shape[0] < 5:
            raise ValueError("Insufficient complete cases after removing zero variance items")

    # calculate four metrics
    tetrachoric = calculate_tetrachoric(data)
    # irt_discriminant = calculate_2pl_irt_discriminant(data)
    scalability_coeff = calculate_scalability_coeff(data)
    item_total_corr = calculate_item_total_corr(data)
    
    # create save df
    save_df = pd.DataFrame({
        'tetrachoric':       tetrachoric,
        # 'irt_discriminant':   irt_discriminant,
        'scalability_coeff':  scalability_coeff,
        'item_total_corr':    item_total_corr,
    })
    for lvl, name in enumerate(df.columns.names):
        save_df[name] = df.columns.get_level_values(lvl).values
    
    # three vote methods: rank → Gaussian-rank → threshold at −0.5
    for m in METRICS:
        ranks = save_df[m].rank(method='first')
        gr    = stats.norm.ppf(ranks / (data.shape[1] + 1))
        save_df[f'{m}_vote'] = (gr >= -0.5).astype(int)
    vote_cols = [f'{m}_vote' for m in METRICS]
    save_df['n_invalid'] = (save_df[vote_cols] == 0).sum(axis=1)
    save_df['majority_vote'] = 1 - (save_df['n_invalid'] >= 2).astype(int)
    save_df['or_vote'] = 1 - (save_df['n_invalid'] >= 1).astype(int)
    save_df['and_vote'] = 1 - (save_df['n_invalid'] == len(METRICS)).astype(int)
    
    gr_scores = []
    for m in METRICS:
        ranks = save_df[m].rank(method='first')
        gr = stats.norm.ppf(ranks / (data.shape[1] + 1))
        save_df[f'{m}_gr'] = gr
        gr_scores.append(gr)
    save_df['gr_mean'] = np.mean(gr_scores, axis=0)
    
    if ablation:
        # 1) GR‑means over every combination of METRICS
        for r in range(2, len(METRICS) + 1):
            for combo in itertools.combinations(METRICS, r):
                gr_cols = [f'{m}_gr' for m in combo]
                colname = 'gr_mean_' + '_'.join(combo)
                save_df[colname] = save_df[gr_cols].mean(axis=1)

        # 2) Sweep threshold from global min→max in 10 steps
        thresholds = np.linspace(-3, 3, 10)
        for thr in thresholds:
            thr_key = f"{thr:.2f}"
            # per‑metric votes at this thr
            for m in METRICS:
                save_df[f'{m}_vote_thr_{thr_key}'] = (save_df[f'{m}_gr'] >= thr).astype(int)
            thr_vote_cols = [f'{m}_vote_thr_{thr_key}' for m in METRICS]

            # aggregate
            n_inv = (save_df[thr_vote_cols] == 0).sum(axis=1)
            save_df[f'majority_vote_thr_{thr_key}'] = 1 - (n_inv >= 2).astype(int)
            save_df[f'or_vote_thr_{thr_key}']       = 1 - (n_inv >= 1).astype(int)
            save_df[f'and_vote_thr_{thr_key}']      = 1 - (n_inv == len(METRICS)).astype(int)


    return save_df
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--global_dataset", type=str, default="gsm")
    parser.add_argument("--inspect_testtaker_num", action="store_true")
    parser.add_argument("--inspect_creator_organization", action="store_true")
    parser.add_argument("--inspect_release_date", action="store_true")
    parser.add_argument("--inspect_num_parameters", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    args = parser.parse_args()

    # load and inspect data
    folder = snapshot_download(repo_id="stair-lab/platinum_detect", repo_type="dataset",)
    df = pd.read_pickle(f"{folder}/{GD2FILENAME[args.global_dataset]}.pkl")
    data = df.values
    print("Shape:", df.shape)
    print("Row-index name:", df.index.name)
    print(df.index[:5])
    for lvl, name in enumerate(df.columns.names):
        vals = df.columns.get_level_values(lvl).unique()[:5]
        print(f"Level {lvl+1} – `{name}`: sample values → {list(vals)}")
    print("Entries values", np.unique(df.values))
    label_flag = True if args.global_dataset in ["gsm", "mmlumath", "syn2plirt", "syn_testtaker_num"] else False
    if label_flag:
        n_bad_total = (df.columns.get_level_values('platinum_label') == 0).sum()
        print(f"Number of problematic items: {n_bad_total}")
    
    if args.inspect_testtaker_num:
        output_dir =Path(f"result/{args.global_dataset}/inspect_testtaker_num")
        os.makedirs(output_dir, exist_ok=True)
        
        def process_job(seed, pct):
            df_shuffled = df.sample(frac=1, random_state=seed).reset_index(drop=True)
            n_subset = int(df_shuffled.shape[0] * pct / 100)
            df_subset = df_shuffled.iloc[:n_subset]
            save_df = main(df_subset)
            fname = f"{args.global_dataset}_{n_subset}_seed{seed}.csv"
            save_df.to_csv(output_dir / fname, index=False)

        seeds = range(10)
        pcts = range(10, 101, 10)
        Parallel(n_jobs=-1)(
            delayed(process_job)(seed, pct)
            for seed in seeds
            for pct in pcts
        )
        
    elif args.inspect_creator_organization:
        output_dir =Path(f"result/{args.global_dataset}/inspect_creator_organization")
        os.makedirs(output_dir, exist_ok=True)
        model_info = pd.read_csv(f"{folder}/model_info.csv")
        model_info = model_info[model_info['name'].isin(df.index)]
        orgs = model_info['creator_organization'].unique().tolist()

        def process_job(seed: int, k: int):
            rng = np.random.default_rng(seed)
            max_attempts = 10
            for _ in range(max_attempts):
                selected_orgs = rng.choice(orgs, size=k, replace=False)
                selected_models = model_info.loc[
                    model_info['creator_organization'].isin(selected_orgs),
                    'name'
                ].tolist()
                df_subset = df.loc[selected_models]
                if df_subset.shape[0] >= 5:
                    break
            else:
                print(f"Skipped k={k}, seed={seed}: only {df_subset.shape[0]} models after {max_attempts} tries")
                return

            save_df = main(df_subset)
            fname = f"{args.global_dataset}_org{k}_seed{seed}.csv"
            save_df.to_csv(output_dir / fname, index=False)

        seeds = range(10)
        ks     = range(1, len(orgs) + 1)
        Parallel(n_jobs=-1)(
            delayed(process_job)(seed, k)
            for seed in seeds
            for k     in ks
        )
        
    elif args.inspect_release_date:
        output_dir = Path(f"result/{args.global_dataset}/inspect_release_date")
        os.makedirs(output_dir, exist_ok=True)
        model_info = pd.read_csv(f"{folder}/model_info.csv")
        model_info = model_info[model_info['name'].isin(df.index)]
        model_info['release_date'] = pd.to_datetime(
            model_info['release_date'], format='%Y/%m/%d'
        )
        unique_dates = sorted(model_info['release_date'].unique())[4:]

        def process_job(cutoff_date):
            names = model_info.loc[
                model_info['release_date'] < cutoff_date, 'name'
            ].tolist()
            df_subset = df.loc[names]
            save_df = main(df_subset)
            fname = f"{args.global_dataset}_before_{cutoff_date.strftime('%Y%m%d')}.csv"
            save_df.to_csv(output_dir / fname, index=False)

        Parallel(n_jobs=-1)(
            delayed(process_job)(cd)
            for cd in unique_dates
        )
    
    elif args.inspect_num_parameters:
        output_dir = Path(f"result/{args.global_dataset}/inspect_num_parameters")
        os.makedirs(output_dir, exist_ok=True)
        model_info = pd.read_csv(f"{folder}/model_info.csv")
        model_info = model_info[model_info['name'].isin(df.index)]
        model_info = model_info.dropna(subset=['num_parameters'])
        model_info['num_parameters'] = model_info['num_parameters'].astype(int)
        unique_sizes = sorted(model_info['num_parameters'].unique())[4:]

        def process_job(cutoff: int):
            names = model_info.loc[
                model_info['num_parameters'] < cutoff, 'name'
            ].tolist()
            df_subset = df.loc[names]
            save_df = main(df_subset)
            fname = f"{args.global_dataset}_below_{cutoff}.csv"
            save_df.to_csv(output_dir / fname, index=False)

        Parallel(n_jobs=-1)(
            delayed(process_job)(size)
            for size in unique_sizes
        )
                
    else:
        output_dir =Path(f"result/{args.global_dataset}")
        os.makedirs(output_dir, exist_ok=True)
        save_df = main(df, args.ablation)
        output_path = os.path.join(output_dir, f"{args.global_dataset}.csv")
        save_df.to_csv(output_path, index=False)
  