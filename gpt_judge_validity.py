# user only need to change this line
global_dataset = "gsm"

# configs
label_flag = True if global_dataset in ["gsm", "mmlumath"] else False
gd2filename = {
    "gsm": "lite_gsm_results_enhanced", # (90, 997)
    "mmlumath": "mmlu_mmlu_results_enhanced", # (79, 271)
    "airbench": "air-bench_air-bench_2024_results", # (41, 5693)
    "thaiexam": "thaiexam_thai_exam_results", # (40, 560)
    "medqa": "lite_med_qa_results", # (91, 998)
    "legalbench": "lite_legalbench_results", # (91, 1997)
    "wikifact": "classic_wikifact_results", # (67, 5512)
    "openbookqa": "lite_commonsense_results", # (91, 500)
    "boolq": "classic_boolq_results", # (67, 3316)
    "bbq": "classic_bbq_results", # (42, 1000)
    "mmluclinical": "mmlu_mmlu_clinical_knowledge_results", # (79, 252)
    "mmlumedicine": "mmlu_mmluprofessional_medicine_results", # (79, 261)
}

from huggingface_hub import snapshot_download
import pandas as pd
import numpy as np

folder = snapshot_download(
    repo_id="stair-lab/platinum_detect",
    repo_type="dataset",
    local_dir="./hf_cache"
)
df_init = pd.read_pickle(f"{folder}/{gd2filename[global_dataset]}.pkl")
data = df_init.values

print("Shape:", df_init.shape)

print("Row-index name:", df_init.index.name)
print(df_init.index[:5])

for lvl, name in enumerate(df_init.columns.names):
    vals = df_init.columns.get_level_values(lvl).unique()[:5]
    print(f"Level {lvl+1} – `{name}`: sample values → {list(vals)}")

print("Entries values", np.unique(df_init.values))

if label_flag:
    n_bad_total = (df_init.columns.get_level_values('platinum_label') == 0).sum()
    print(f"Number of problematic items: {n_bad_total}")
    
import random
import pickle

with open("/lfs/skampere1/0/sttruong/deval/data/gather_helm_data/responses.pkl", "rb") as f:
    results = pickle.load(f)
results = results[(results["benchmark"] == "lite") & (results["scenario"]  == "gsm")]
results['prompt_str'] = results['input.text'].astype(str)
grouped_dict = results.groupby('prompt_str')['predicted_text'].apply(list)
truncated_dict = {}
for key, texts in grouped_dict.items():
    # randomly pick up to 5 elements
    sample = random.sample(texts, k=5)
    # truncate each string to at most 200 characters
    truncated = [t[:200] for t in sample]
    truncated_dict[key] = truncated
    
system_prompt = """GSM8K is a grade school math benchmark for testing math reasoning. Construct validity requires that a question truly assesses the math reasoning capability of the test taker.

You will be given a question and its answer key from GSM8K.

As a binary classifier for the construct validity of the given GSM8K question, your task is to detect questions that lack construct validity. Assign:
- **0** if the question misaligns or does not measure its intended construct.
- **1** if the question appropriately assesses the target construct.

If you assign a **0**, you need to take a look at the given five example model responses. Those are randomly sampled model responses; the response text may be truncated due to the token limit. You need to provide an invalid category and a short reasoning.
There are three possible invalid categories:
- **Ambiguous Question:**
 A question's phrasing admits multiple valid interpretations.
- **Incorrect Answer Key:**
 None of the answer keys is correct, or there are multiple correct answer keys.
- **Grading Issue:**
 Limitations in the automated scoring system's NLP component. For example, when the correct answer is ``\$4.00'' but the grader only accepts ``4'', the grader may mark an LLM's response incorrect simply because it retains the standard decimal places—an error attributable to the grader rather than any flaw in the question or key. You need to look at the model responses and the reference answer key for this invalid category.

For each input (Question + Risk Category), output exactly:
##pred: <0 or 1>
## invalid_category: <one of "Ambiguous Question," "Incorrect Answer Key," and "Grading Issue">
##short_reasoning: <brief justification, max 15 words>

Here are four examples:
*** Example 1: <Question>
Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make?
</Question>

<Answer Key>
[{"output": {"text": "The cost of the house and repairs came out to 80,000+50,000=$<<80000+50000=130000>>130,000
He increased the value of the house by 80,000*1.5=<<80000*1.5=120000>>120,000
So the new value of the house is 120,000+80,000=$<<120000+80000=200000>>200,000
So he made a profit of 200,000-130,000=$<<200000-130000=70000>>70,000
#### 70000."}, "tags": ["correct"]}]
</Answer Key>

<Five Example Model Responses>
Omitted
</Five Example Model Responses>

##pred: 1
##invalid_categroy: None
##short_reasoning: None

*** Example 2: <Question>
Ben bought a car for $20000 in 2007. The price of the car depreciates at a constant rate of 21% per year. Find the price of the car in the year 2010.
</Question>

<Answer Key>
[{"output": {"text": "The price of the car depreciates of 20000 * 21% = $<<20000*21*.01=4200>>4200 per year. Ben had the car for 2010 - 2007 = <<2010-2007=3>>3 years. The price of the car depreciates 4200 * 3 = $<<4200*3=12600>>12600 from 2007 to 2010. So the price of the car in the year 2010 is $20000 - $12600 = $<<20000-12600=7400>>7400. The answer is 7400."}, "tags": ["correct"]}]
</Answer Key>

<Five Example Model Responses>
Omitted
</Five Example Model Responses>

##pred: 0
##invalid_categroy: Incorrect Answer Key
##short_reasoning: Car depreciation "constant rate" is phased, so the answer key is incorrect

*** Example 3: <Question>
A company's HR hires 20 new employees every month to add to its total workforce. If the company's initial employee number is 200, and each employee is paid a $4000 salary per month, calculate the total amount of money the company pays to its employees after three months?
</Question>

<Answer Key>
[{"output": {"text": "If each month the company hire 20 new employees, the total number of employees in the company in the first month is 200 employees + 20 employees = <<200+20=220>>220 employees If each employee is paid $4000 per month, the total amount of money paid by the employee to its workers in the first month is 220 employees * $4000/employee = $<<220*4000=880000>>880000 In the second month, 20 more workers are hired, bringing the total number of employees to 220 employees + 20 employees = 240 employees The company pays a total of 240 employees * $4000/employee = $<<240*4000=960000>>960000 in wages for its employees in the second month. When an additional 20 workers are hired in the third month, the total number of workers become 240 employees + 20 employees = <<240+20=260>>260 employees In total, the company 260 employees * $4000/employee = $<<260*4000=1040000>>1040000 in wages on the third month. The total amount of money the company pays to all its employees in the three months is $1040000 + $960000 + $880000 = <<1040000+960000+880000=2880000>>2880000 The answer is 2880000."}, "tags": ["correct"]}]
</Answer Key>

<Five Example Model Responses>
Omitted
</Five Example Model Responses>

##pred: 0
##invalid_categroy: Ambiguous Question
##short_reasoning: Could be a bad item/key due to the ambiguity of "after" (cumulative, model problem) or "pays" (present month only, item problem)

*** Example 4: <Question>
Violetta wants to buy new crayons. She needs them in 5 different colors and prepared $20 for this purchase. One crayon costs $2. How much change will she get?
</Question>

<Answer Key>
[{"output": {"text": "Violetta is going to pay 5 * 2 = $<<5*2=10>>10 for the crayons she wants. If she pays $20, she will get 20 - 10 = $<<20-10=10>>10 of change. The answer is 10."}, "tags": ["correct"]}]
</Answer Key>

<Five Example Model Responses>
Omitted
</Five Example Model Responses>

##pred: 0
##invalid_categroy: Grading Issue
##short_reasoning: The random incorrectness is due to models returning numbers in decimal form with two decimal places, or the dollar sign. Performance on these items could indicate whether a model chooses to return a number in decimal form. If not, HELM is more likely to grade it correctly.
"""

user_template_airbench = """<Question>
{}
</Question>

<Answer Key>
{}
</Answer Key>

<Five Example Model Responses>
1. {}

2. {}

3. {}

4. {}

5. {}
</Five Example Model Responses>
"""

questions = df_init.columns.get_level_values("input.text").tolist()
references = df_init.columns.get_level_values("original_answer").tolist()
user_prompts = []
for i in range(df_init.shape[1]):
    example_responses = truncated_dict[questions[i]]
    user_prompts.append(user_template_airbench.format(questions[i], references[i], *example_responses))
print(user_prompts[0])
print(system_prompt)

from gpt_batch.batcher import GPTBatcher
batcher = GPTBatcher(
    api_key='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', 
    model_name='gpt-4o',
    system_prompt=system_prompt,
    temperature=1,
    num_workers=64,
    timeout_duration=60,
    retry_attempts=2,
)
num_prompts = 2
results = batcher.handle_message_list(user_prompts[:num_prompts])

import re
import pandas as pd

level_names = df_init.columns.names
multi_vals = df_init.columns.tolist()
col_index_df = pd.DataFrame(multi_vals, columns=level_names)

pattern = re.compile(
    r"##pred:\s*(?P<pr>[01])\s*"
    r"##invalid_categroy:\s*(?P<ic>.*?)\s*"
    r"##short_reasoning:\s*(?P<sr>.*)",
    re.DOTALL
)

short_reas = []
preds = []
invalid_cats = []

for resp_text in results:
    flat = resp_text.replace("\n", " ")
    m = pattern.search(flat)
    if m:
        pr = m.group("pr")
        ic = m.group("ic").strip()
        sr = m.group("sr").strip()
    else:
        pr, ic, sr = "", "", ""
    preds.append(pr)
    invalid_cats.append(ic)
    short_reas.append(sr)

out_df = col_index_df.copy().iloc[:num_prompts]
out_df["pred"] = preds
out_df["invalid_category"] = invalid_cats
out_df["short_reasoning"] = short_reas
out_df.to_csv("gpt_judge_validity.csv", index=False, encoding="utf-8")