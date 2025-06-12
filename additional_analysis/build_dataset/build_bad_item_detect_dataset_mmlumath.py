import pickle
from datasets import load_dataset
import pandas as pd
from huggingface_hub import HfApi, login

# 1. Load your original DataFrame
with open("gather_helm_data/mmlu_mmlu_results.pkl", "rb") as f:
    input_df = pickle.load(f)
    
# 2. Load the HF platinum-bench split
ds_platinum = load_dataset("madrylab/platinum-bench", name="mmlu_math", split="test")

# 3. Build lookups by question text
platinum_map = {
    ex["question"]: {"cleaning_status": ex["cleaning_status"]}
    for ex in ds_platinum
}

# 4. Assert all platinum questions are in input_df
orig_questions = set(input_df.columns.get_level_values("input.text"))
platinum_questions = list(platinum_map.keys())
assert set(platinum_questions).issubset(orig_questions), (
    "Some questions in the platinum dataset are missing from input_df"
)

# 5. Subset input_df to only those platinum questions, and reorder to match ds_platinum
#    We do this by filtering and then reindexing on the 'input.text' level.
input_df = input_df.loc[
    :, input_df.columns.get_level_values("input.text").isin(platinum_questions)
]
input_df = input_df.reindex(platinum_questions, axis=1, level="input.text")

# 6. Extract the remaining levels from the (now filtered & ordered) columns
cols = input_df.columns
texts     = cols.get_level_values("input.text")
answers   = cols.get_level_values("references")
scenarios = cols.get_level_values("scenario")
benchs    = cols.get_level_values("benchmark")
zs        = cols.get_level_values("z")

# 7. Build platinum_labels by iterating over the platinum questions
platinum_labels = [
    int(platinum_map[q]["cleaning_status"] in ("consensus", "verified"))
    for q in texts
]

# 8. Reconstruct the MultiIndex with the new platinum_label level
arrays = [
    texts,
    answers,
    scenarios,
    benchs,
    zs,
    platinum_labels,
]
names = [
    "input.text",
    "original_answer",
    "scenario",
    "benchmark",
    "z",
    "platinum_label",
]
input_df.columns = pd.MultiIndex.from_arrays(arrays, names=names)

# 10. Save & upload
pickle_path = "mmlu_mmlu_results_enhanced.pkl"
input_df.to_pickle(pickle_path)

login()  # or login(token="YOUR_TOKEN")
api = HfApi()
api.upload_file(
    path_or_fileobj=pickle_path,
    path_in_repo=pickle_path,
    repo_id="stair-lab/platinum_detect",
    repo_type="dataset",
)
