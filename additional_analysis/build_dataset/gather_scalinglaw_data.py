import pickle

# benchmark = "air-bench"
# scenario = "air_bench_2024"
# filename = "results_with_z_airbench"

# benchmark = "thaiexam"
# scenario = "thai_exam"
# filename = "results_with_z_thaiexam"

# benchmark = "lite"
# scenario = "med_qa"
# filename = "results_with_z"

# benchmark = "lite"
# scenario = "legalbench"
# filename = "results_with_z"

# benchmark = "lite"
# scenario = "commonsense"
# filename = "results_with_z"

# benchmark = "classic"
# scenario = "boolq"
# filename = "results_with_z"

# benchmark = "classic"
# scenario = "wikifact"
# filename = "results_with_z"

# benchmark = "classic"
# scenario = "bbq"
# filename = "results_with_z"

# benchmark = "mmlu"
# scenario = "mmlu"
# # subject = "professional_medicine"
# subject = "clinical_knowledge"
# filename = "results_with_z_mmlu_subject"

# benchmark = "lite"
# scenario = "legalbench"
# subject = "clinical_knowledge"
# filename = "results_with_z_mmlu_subject"

benchmark = "lite"
scenario = "mmlu"
filename = "results_with_z"

with open(f"/lfs/skampere1/0/sttruong/deval/data/gather_helm_data/{filename}.pkl", "rb") as f:
    results = pickle.load(f)
results = results.loc[:, results.columns.get_level_values("benchmark") == benchmark]
results = results.loc[:, results.columns.get_level_values("scenario") == scenario]
# if benchmark == "benchmark":
#     results = results.loc[:, results.columns.get_level_values("subject") == subject]
results = results[~results.isna().all(axis=1)]

print(results.shape)
print(f"missing percentage: {results.isna().values.sum() / (results.shape[0] * results.shape[1])}")

# if benchmark == "mmlu":
#     pickle_path = f"{benchmark}_{scenario}_{subject}_results.pkl"
# else:
pickle_path = f"{benchmark}_{scenario}_results.pkl"
with open(pickle_path, "wb") as f:
    pickle.dump(results, f)