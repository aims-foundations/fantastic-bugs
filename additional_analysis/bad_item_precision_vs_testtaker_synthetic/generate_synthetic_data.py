import numpy as np
import pandas as pd
import os

# Set random seed for reproducibility
np.random.seed(42)

# Parameters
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
n_bad = int(0.2 * n_questions)  # 10% of questions
bad_q = np.random.choice(n_questions, size=n_bad, replace=False)

# For each bad question, override responses to 25% correct at random
for j in bad_q:
    resp[:, j] = np.random.binomial(1, 0.25, size=n_takers)

flip_mask = np.random.rand(n_takers, n_questions) < 0.10
# Flip those entries: 0→1 and 1→0
resp[flip_mask] = 1 - resp[flip_mask]

# 5. Build "long" DataFrame
question_names = [f"question_{j}" for j in range(n_questions)]
taker_names = [f"test_taker_{i}" for i in range(n_takers)]

item = np.tile(question_names, n_takers)
model = np.repeat(taker_names, n_questions)
resp_flat = resp.flatten()

# Flag questions: 1 for bad, 0 otherwise
flag_questions = np.zeros(n_questions, dtype=int)
flag_questions[bad_q] = 1
flag = np.tile(flag_questions, n_takers)

df_long = pd.DataFrame({
    'item': item,
    'model': model,
    'resp': resp_flat,
    'flag': flag
})


# Save long-format data
df_long.to_csv(f'long.csv', index=False)
print(df_long.shape)

# Save theta and z
theta_df = pd.DataFrame({'model': taker_names, 'theta': theta})
theta_df.to_csv(f'theta.csv', index=False)

z_df = pd.DataFrame({'item': question_names, 'z': z})
z_df.to_csv(f'z.csv', index=False)
