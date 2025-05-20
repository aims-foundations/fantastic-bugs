import numpy as np
import pandas as pd
from scipy.special import expit  # logistic function

# 1) Set random seed and sizes
np.random.seed(42)
n_takers = 100
n_items  = 200

# 2) Build discrimination (a) uniformly from -1 to 1
a = np.linspace(-1.0, 1.0, n_items)
b = np.random.normal(loc=0.0, scale=1.0, size=n_items)  # difficulties

# 4) Simulate latent abilities θ_j ∼ N(0,1)
theta = np.random.normal(0, 1, size=n_takers)

# 5) Compute P_ij = logistic(a_i * (θ_j - b_i)), then sample responses
#    Resulting matrix shape: (n_takers, n_items)
P = expit(np.outer(theta, a) - b * a)  # expit( a_i*(θ_j - b_i) )
responses = np.random.binomial(1, P)

# 5.5) Randomly flip 10% of all responses
n_total = responses.size
n_flip = int(0.20 * n_total)
flat_idx = np.random.choice(n_total, size=n_flip, replace=False)
row_idx, col_idx = np.unravel_index(flat_idx, responses.shape)
responses[row_idx, col_idx] = 1 - responses[row_idx, col_idx]

# 6) Wrap in a DataFrame, name columns, shuffle columns
row_labels = [f"test_taker_{j}" for j in range(n_takers)]
df = pd.DataFrame(
    responses,
    columns=[f"item_{i}" for i in range(n_items)],
    index=row_labels
)
# ensure the index itself has no "name"
df.index.name = None
# shuffle the columns
df = df.sample(frac=1, axis=1, random_state=42)

# 7) Write to CSV without row indices
print(df.shape)
output_path = "simulated_irt_data.csv"
df.to_csv(output_path)

# 8) Extract numeric index and assign flags
df_long = df.reset_index().melt(
    id_vars='index', 
    var_name='item', 
    value_name='resp'
).rename(columns={'index': 'model'})

df_long['item_idx'] = df_long['item'].str.split('_').str[1].astype(int)
# flag = 1 for all items whose a < 0
df_long['flag'] = (a[df_long['item_idx']] < 0).astype(int)
df_long = df_long.drop(columns='item_idx')

# 9) Save to CSV
print(df_long.shape)
output_path = "long.csv"
df_long.to_csv(output_path, index=False)