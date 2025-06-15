import numpy as np
import pandas as pd
from huggingface_hub import login, HfApi
np.random.seed(42)

n_takers = 300
n_questions = 500

# 1. Simulate abilities (theta) and difficulties (z)
theta = np.random.randn(n_takers)
z = np.random.randn(n_questions)

# 2. Compute probability of correct response: sigmoid(theta + z)
prob = 1 / (1 + np.exp(-(theta[:, None] + z[None, :])))

# 3. Sample binary responses
resp = np.random.binomial(1, prob)

# 4. Introduce "bad" questions
n_bad = int(0.2 * n_questions)
bad_q = np.random.choice(n_questions, size=n_bad, replace=False)
# For each bad question, override responses to 25% correct at random
for j in bad_q:
    resp[:, j] = np.random.binomial(1, 0.25, size=n_takers)

# 5. random flip noise
flip_mask = np.random.rand(n_takers, n_questions) < 0.10
resp[flip_mask] = 1 - resp[flip_mask]

# build MultiIndex columns
flags = np.ones(n_questions, dtype=int)
flags[bad_q] = 0
question_names = [f"question_{j}" for j in range(n_questions)]
cols = pd.MultiIndex.from_arrays(
    [flags, question_names], names=["platinum_label", "input.text"]
)
# assemble DataFrame in matrix form
df = pd.DataFrame(
    data=resp,
    index=[f"test_taker_{i}" for i in range(n_takers)],
    columns=cols
)
# save as pickle (matrix form with MultiIndex)
pickle_path = "syn_testtaker_num_data.pkl"
df.to_pickle(pickle_path)
# upload to HF
login()
api = HfApi()
api.upload_file(
    path_or_fileobj=pickle_path,
    path_in_repo=pickle_path,
    repo_id="stair-lab/platinum_detect",
    repo_type="dataset",
)