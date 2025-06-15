import numpy as np
import pandas as pd
from scipy.special import expit
from huggingface_hub import login, HfApi

# 1) Set random seed and sizes
np.random.seed(42)
n_takers = 100
n_questions  = 200

# 2) Build discrimination (a) uniformly from -1 to 1
a = np.linspace(-1.0, 1.0, n_questions)

# 3) Build difficulties b_i ∼ N(0,1)
b = np.random.normal(loc=0.0, scale=1.0, size=n_questions)

# 4) Simulate latent abilities θ_j ∼ N(0,1)
theta = np.random.normal(0, 1, size=n_takers)

# 5) Compute P_ij = logistic(a_i * (θ_j + b_i)), then sample responses
#    Resulting matrix shape: (n_takers, n_questions)
P = expit(np.outer(theta, a) + b * a)
responses = np.random.binomial(1, P)

# 5.5) Randomly flip 20% of all responses
n_total = responses.size
n_flip = int(0.20 * n_total)
flat_idx = np.random.choice(n_total, size=n_flip, replace=False)
row_idx, col_idx = np.unravel_index(flat_idx, responses.shape)
responses[row_idx, col_idx] = 1 - responses[row_idx, col_idx]

# 6) Wrap in a DataFrame with a MultiIndexon the columns, then shuffle
flags = (a > 0).astype(int) # flag = 1 if a_i > 0 else 0
question_names = [f"question_{i}" for i in range(n_questions)]
multi_cols = pd.MultiIndex.from_arrays(
    [flags, question_names],
    names=['platinum_label', 'input.text']
)
df = pd.DataFrame(
    responses,
    columns=multi_cols,
    index=[f"test_taker_{j}" for j in range(n_takers)]
)
df.index.name = None
# shuffle the columns (preserves the MultiIndex structure)
df = df.sample(frac=1, axis=1, random_state=42)
print(df.shape)

# 7) Save to pickle
pickle_path = "syn_2pl_irt_data.pkl"
df.to_pickle(pickle_path)

# 8) Upload to Hugging Face
login()
api = HfApi()
api.upload_file(
    path_or_fileobj=pickle_path,
    path_in_repo=pickle_path,
    repo_id="stair-lab/platinum_detect",
    repo_type="dataset",
)