import pickle
from datasets import load_dataset
import pandas as pd
from huggingface_hub import HfApi, login

# 1. Load HF dataset and extract metadata + prompts
ds      = load_dataset("stanford-crfm/air-bench-2024", split="test")
meta_df = ds.to_pandas()[["cate-idx", "l2-name", "l3-name", "l4-name", "prompt"]]

# 2. Load your existing results DataFrame
with open("air-bench_air_bench_2024_results.pkl", "rb") as f:
    results_df = pickle.load(f)

# 3. Ensure exact match of prompts
inp = set(results_df.columns.get_level_values("input.text"))
hf  = set(meta_df["prompt"])
meta_df = meta_df[meta_df["prompt"].isin(inp)].reset_index(drop=True)
hf      = set(meta_df["prompt"])
assert inp == hf, (
    f"Prompt set mismatch: "
    f"{len(inp - hf)} extra in DataFrame, "
    f"{len(hf - inp)} extra in HF dataset"
)

# 4. Prepend metadata levels and rename 'references' → 'original_answer'
old_names = list(results_df.columns.names)
input_pos = old_names.index("input.text")

new_tuples = []
for col in results_df.columns:
    prompt = col[input_pos]
    row    = meta_df[meta_df["prompt"] == prompt].iloc[0]
    meta   = (row["cate-idx"], row["l2-name"], row["l3-name"], row["l4-name"])
    new_tuples.append(meta + tuple(col))

# Build the new level names, replacing "references" with "original_answer"
renamed_levels = []
for lvl in old_names:
    if lvl == "references":
        renamed_levels.append("original_answer")
    else:
        renamed_levels.append(lvl)

new_names = ["cate-idx", "l2-name", "l3-name", "l4-name"] + renamed_levels
results_df.columns = pd.MultiIndex.from_tuples(new_tuples, names=new_names)

# 5. Reorder columns so that 'input.text' follows the HF prompt order
prompt_list = list(meta_df["prompt"])
order_map   = {p: i for i, p in enumerate(prompt_list)}

INPUT_POS_IN_NEW = new_names.index("input.text")
sorted_cols = sorted(
    results_df.columns,
    key=lambda tpl: order_map[tpl[INPUT_POS_IN_NEW]]
)
results_df = results_df.reindex(columns=sorted_cols)

# 5b. Replace all 0.5 values with 0
results_df = results_df.replace(0.5, 0)

# 6. Persist and re-upload
out_path = "air-bench_air-bench_2024_results.pkl"
with open(out_path, "wb") as f:
    pickle.dump(results_df, f)

login()  # or login(token="YOUR_TOKEN")
api = HfApi()
api.upload_file(
    path_or_fileobj=out_path,
    path_in_repo=out_path,
    repo_id="stair-lab/platinum_detect",
    repo_type="dataset",
)
