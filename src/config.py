"""
Configuration constants for the Fantastic Bugs project.

This module defines dataset mappings, metric names, and display configurations.
"""

# Dataset name to pickle filename mapping
# Format: "short_name": "pickle_filename.pkl" with (n_models, n_items) shape in comments
GD2FILENAME = {
    "gsm": "lite_gsm_results_enhanced.pkl",                    # (90, 997)
    "mmlumath": "mmlu_mmlu_results_enhanced.pkl",              # (79, 271)
    "airbench": "air-bench_air-bench_2024_results.pkl",        # (41, 5693)
    "thaiexam": "thaiexam_thai_exam_results.pkl",              # (40, 560)
    "medqa": "lite_med_qa_results.pkl",                        # (91, 998)
    "legalbench": "lite_legalbench_results.pkl",               # (91, 1997)
    "wikifact": "classic_wikifact_results.pkl",                # (67, 5512)
    "openbookqa": "lite_commonsense_results.pkl",              # (91, 500)
    "boolq": "classic_boolq_results.pkl",                      # (67, 3316)
    "bbq": "classic_bbq_results.pkl",                          # (42, 1000)
    "mmluclinical": "mmlu_mmlu_clinical_knowledge_results.pkl",# (79, 252)
    "mmlumedicine": "mmlu_mmluprofessional_medicine_results.pkl", # (79, 261)
    "mmlu5subject": "lite_mmlu_results.pkl",                   # (91, 565)
    "syn2plirt": "syn_2pl_irt_data.pkl",                       # (100, 200)
    "syn_testtaker_num": "syn_testtaker_num_data.pkl",         # (300, 500)
}

# Primary metrics used for detecting problematic items
METRICS = ['tetrachoric', 'scalability_coeff', 'item_total_corr']

# Baseline comparison methods
BASELINES = ["prediction_variance", "fleiss_kappa"]

# Voting schemes for aggregating metric decisions
VOTES = ['majority_vote', 'or_vote', 'and_vote']

# Human-readable display names for plots and reports
DISPLAY_NAME = {
    'tetrachoric': "Tetrachoric Correlation",
    'scalability_coeff': "Item Scalability",
    'item_total_corr': "Item-total Correlation",
    'gr_mean': 'Gaussian Rank Mean',
    'majority_vote': "Majority Vote",
    'or_vote': "OR Vote",
    'and_vote': "AND Vote",
    'prediction_variance': "Pred Variance",
    'fleiss_kappa': "Fleiss Kappa",
}
