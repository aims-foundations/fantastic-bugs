import pickle
from datasets import load_dataset
import pandas as pd
from huggingface_hub import HfApi, login

# 10. Save & upload
pickle_path = "air-bench_air_bench_2024_results.pkl"

login()  # or login(token="YOUR_TOKEN")
api = HfApi()
api.upload_file(
    path_or_fileobj=pickle_path,
    path_in_repo=pickle_path,
    repo_id="stair-lab/platinum_detect",
    repo_type="dataset",
)
