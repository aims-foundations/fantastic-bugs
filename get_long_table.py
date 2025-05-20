# user only need to change this line
global_dataset = "gsm"

# configs
label_flag = True if global_dataset in ["gsm", "mmlumath"] else False
gd2filename = {
    "gsm": "lite_gsm_results_enhanced", # (90, 997)
    "mmlumath": "mmlu_mmlu_results_enhanced", # (79, 271)
    "airbench": "air-bench_air-bench_2024_results", # (41, 5129)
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


records = []
for model in df_init.index:
    for col in df_init.columns:
        # col is a tuple: (question, answer, scenario, …, platinum_label)
        item, *_, flag = col
        resp = df_init.at[model, col]
        records.append({
            "item": item,
            "model": model,
            "resp": resp,
            "flag": 1 - flag  
        })

df_long = pd.DataFrame(records)
df_long.to_csv("long.csv", index=False)
print(df_long.shape)