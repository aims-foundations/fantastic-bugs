import pickle
from datasets import load_dataset
import pandas as pd
from huggingface_hub import HfApi, login

# 1. Load your original DataFrame
with open("gather_helm_data/lite_gsm_results.pkl", "rb") as f:
    input_df = pickle.load(f)

# 2. Load the two HF datasets
ds          = load_dataset("openai/gsm8k",            "main", split="test")
ds_platinum = load_dataset("madrylab/gsm8k-platinum", "main", split="test")

# 3. Build lookups by question text
main_map = { ex["question"]: ex["answer"] for ex in ds }
platinum_map = {
    ex["question"]: {"answer": ex["answer"], "status": ex["cleaning_status"]}
    for ex in ds_platinum
}

# 4. Assert that every question in input_df is in the main ds
texts = input_df.columns.get_level_values("input.text")
missing = set(texts) - set(main_map.keys())
assert not missing, f"These questions are missing from openai/gsm8k: {missing}"

# 5. Pull out the other existing levels (except "references")
levels = {
    name: input_df.columns.get_level_values(name)
    for name in ["input.text", "scenario", "benchmark", "z"]
}

# 6. Build the new lists for each level
orig_answers     = []
platinum_answers = []
platinum_labels  = []

for q in levels["input.text"]:
    # original_answer from main_map (must exist, due to the assert)
    orig_answers.append(main_map[q])
    # platinum dataset: may or may not exist
    if q in platinum_map:
        entry = platinum_map[q]
        platinum_answers.append(entry["answer"])
        platinum_labels.append(int(entry["status"] in ("consensus", "verified")))
    else:
        # question not in platinum; mark as label=0
        platinum_answers.append(None)
        platinum_labels.append(0)

# 7. Reconstruct the MultiIndex with the updated original/platinum fields
arrays = [
    levels["input.text"],
    orig_answers,
    levels["scenario"],
    levels["benchmark"],
    levels["z"],
    platinum_answers,
    platinum_labels,
]
names = [
    "input.text",
    "original_answer",
    "scenario",
    "benchmark",
    "z",
    "platinum_answer",
    "platinum_label",
]

input_df.columns = pd.MultiIndex.from_arrays(arrays, names=names)

# 8. Save & upload
pickle_path = "lite_gsm_results_enhanced.pkl"
input_df.to_pickle(pickle_path)

login()  # or login(token="YOUR_TOKEN")
api = HfApi()
api.upload_file(
    path_or_fileobj=pickle_path,
    path_in_repo=pickle_path,
    repo_id="stair-lab/platinum_detect",
    repo_type="dataset",
)
