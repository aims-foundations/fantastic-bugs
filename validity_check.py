import argparse
import os
from huggingface_hub import snapshot_download
import pandas as pd
import numpy as np
from pyrelimri.tetrachoric_correlation import tetrachoric_corr
from tqdm import tqdm
import scipy.stats as stats
from pathlib import Path
from constants import GD2FILENAME, METRICS
from joblib import Parallel, delayed
import itertools
from sklearn.ensemble import IsolationForest
from statsmodels.stats.inter_rater import fleiss_kappa
from hardy_functions import scalability_coefs, calculate_2pl_irt_discriminant
# import tempfile
# import json
# from py_irt.config import IrtConfig
# from py_irt.dataset import Dataset
# from py_irt.training import IrtModelTrainer
# from two_param_logistic import TwoParamLogistic

def calculate_tetrachoric(data):
    n_questions = data.shape[1]
    corr_matrix = np.zeros((n_questions, n_questions))
    for i in tqdm(range(n_questions)):
        for j in range(i, n_questions):
            r = tetrachoric_corr(data[:, i], data[:, j])
            corr_matrix[i, j] = corr_matrix[j, i] = r
    return np.nanmean(corr_matrix, axis=1)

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

# def calculate_2pl_irt_discriminant(data: np.ndarray, epochs=500, device="cpu") -> np.ndarray:
#     n_models, n_items = data.shape
#     data_organized = [
#         {
#             "subject_id": f"lm_{i+1}",
#             "responses": {f"item_{j+1}": int(data[i, j]) for j in range(n_items)}
#         }
#         for i in range(n_models)
#     ]
#     tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonlines", delete=False)
#     for row in data_organized:
#         tmp.write(json.dumps(row) + "\n")
#     tmp.flush()
#     jsonl_path = tmp.name
#     tmp.close()
        
#     config = IrtConfig(model_type=TwoParamLogistic, priors="hierarchical")
#     trainer = IrtModelTrainer(
#         config=config,
#         data_path=jsonl_path,
#         dataset=None
#     )
#     trainer.train(epochs=epochs, device="cpu")
#     discriminations = [np.exp(i) for i in trainer.best_params["disc"]]  # Since parameter in log space
#     return discriminations

def calculate_prediction_variance(data):
    return np.var(data, axis=0)

def calculate_fleiss_kappa_score(data):
    table = np.array([
        [(data[:, j] == 0).sum(), (data[:, j] == 1).sum()]
        for j in range(data.shape[1])
    ])
    return fleiss_kappa(table)

def main(df):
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
    irt_discriminant = calculate_2pl_irt_discriminant(data)
    scalability_coeff = calculate_scalability_coeff(data)
    item_total_corr = calculate_item_total_corr(data)
    pred_var          = calculate_prediction_variance(data)
    fleiss_kappa_val  = calculate_fleiss_kappa_score(data)
    
    # create save df
    save_df = pd.DataFrame({
        'tetrachoric':       tetrachoric,
        'irt_discriminant':   irt_discriminant,
        'scalability_coeff':  scalability_coeff,
        'item_total_corr':    item_total_corr,
        'prediction_variance':      pred_var,
        'fleiss_kappa':            fleiss_kappa_val,
    })
    for lvl, name in enumerate(df.columns.names):
        save_df[name] = df.columns.get_level_values(lvl).values
    
    # three vote methods: rank → Gaussian-rank → threshold at −0.5
    gr_scores = []
    for m in METRICS:
        ranks = save_df[m].rank(method='first')
        gr    = stats.norm.ppf(ranks / (data.shape[1] + 1))
        save_df[f'{m}_gr'] = gr
        gr_scores.append(gr)
        save_df[f'{m}_vote'] = (gr >= -0.5).astype(int)
    vote_cols = [f'{m}_vote' for m in METRICS]
    save_df['gr_mean'] = np.mean(gr_scores, axis=0)
    save_df['n_invalid'] = (save_df[vote_cols] == 0).sum(axis=1)
    save_df['majority_vote'] = 1 - (save_df['n_invalid'] >= 2).astype(int)
    save_df['or_vote'] = 1 - (save_df['n_invalid'] >= 1).astype(int)
    save_df['and_vote'] = 1 - (save_df['n_invalid'] == len(METRICS)).astype(int)
    
    return save_df
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--global_dataset", type=str, default="gsm")
    parser.add_argument("--inspect_testtaker_num", action="store_true")
    parser.add_argument("--inspect_creator_organization", action="store_true")
    parser.add_argument("--inspect_release_date", action="store_true")
    parser.add_argument("--inspect_num_parameters", action="store_true")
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
        Parallel(n_jobs=64)(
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
        Parallel(n_jobs=64)(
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

        Parallel(n_jobs=64)(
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

        Parallel(n_jobs=64)(
            delayed(process_job)(size)
            for size in unique_sizes
        )
                
    else:
        output_dir =Path(f"result/{args.global_dataset}")
        os.makedirs(output_dir, exist_ok=True)
        save_df = main(df)
        output_path = os.path.join(output_dir, f"{args.global_dataset}.csv")
        save_df.to_csv(output_path, index=False)