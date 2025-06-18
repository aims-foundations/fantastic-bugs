import pandas as pd
import os
import glob

def evaluate_exact_match(csv_path):
    basename = os.path.basename(csv_path)
    iter_num = int(basename[-5])

    df = pd.read_csv(csv_path)
    pred_col = 'pred'
    iter_pred_col = f'iter{iter_num}_pred'

    mask = df[pred_col].notna() & df[pred_col].astype(str).str.strip().ne('')
    df_filtered = df[mask]

    df_filtered['exact_match'] = df_filtered[pred_col] == df_filtered[iter_pred_col]

    total = len(df_filtered)
    matches = df_filtered['exact_match'].sum()
    pct = matches / total * 100

    print(f"{basename}: {matches} / {total} exact matches ({pct:.2f}%)")

if __name__ == "__main__":
    csv_files = glob.glob('result/train_judge_gsm_iter?.csv')
    for path in sorted(csv_files):
        evaluate_exact_match(path)
