import pickle
from huggingface_hub import HfApi, login

# List of your pickle files
pickle_paths = [
    # "thaiexam_thai_exam_results.pkl",
    # "lite_med_qa_results.pkl",
    # "lite_legalbench_results.pkl",
    # "classic_boolq_results.pkl",
    # "classic_bbq_results.pkl",
    # "classic_wikifact_results.pkl",
    # "lite_commonsense_results.pkl"
    # "mmlu_mmlu_clinical_knowledge_results.pkl",
    # "mmlu_mmluprofessional_medicine_results.pkl"
    "lite_mmlu_results.pkl"
]

# Log in and initialize API
login()  # or login(token="YOUR_TOKEN")
api = HfApi()

for pkl in pickle_paths:
    # 1) Load the DataFrame
    with open(pkl, "rb") as f:
        df = pickle.load(f)
    
    # 2) Rename the MultiIndex level 'references' → 'original_answer'
    new_level_names = [
        "original_answer" if lvl == "references" else lvl
        for lvl in df.columns.names
    ]
    df.columns.names = new_level_names

    # 3) (Optional) overwrite the original pickle, or write to a new file
    out_path = pkl
    with open(out_path, "wb") as f:
        pickle.dump(df, f)
    
    # 4) Upload back to your HF dataset repo
    api.upload_file(
        path_or_fileobj=out_path,
        path_in_repo=out_path,
        repo_id="stair-lab/platinum_detect",
        repo_type="dataset",
    )

