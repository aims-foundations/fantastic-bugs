"""
LLM-based validity judgment for benchmark questions.

This module uses an LLM (e.g., OpenAI o1) to assess whether benchmark
questions have construct validity issues such as:
- Ambiguous questions
- Incorrect answer keys
- Grading issues
"""

import os
import re
import pickle
import argparse
from concurrent.futures import ThreadPoolExecutor, wait

import pandas as pd
import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

from openai import OpenAI
from together import Together
from anthropic import Anthropic

from src.config import GD2FILENAME


class Batcher:
    """Batch processing utility for LLM API calls."""

    def __init__(
        self,
        api_name,  # together/vllm/anthropic/openai
        api_key,
        model_name,
        temperature,
        system_prompt="",
        max_token=256,
        num_workers=64,
        timeout_duration=60,
        retry_attempts=2,
        api_base_url=None,
    ):
        if api_name in ["vllm", "openai"]:
            self.client = OpenAI(api_key=api_key)
        elif api_name == "together":
            self.client = Together(api_key=api_key)
        elif api_name == "anthropic":
            self.client = Anthropic(api_key=api_key)
        else:
            raise ValueError("Invalid API name")

        self.model_name = model_name
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.num_workers = num_workers
        self.timeout_duration = timeout_duration
        self.retry_attempts = retry_attempts
        self.miss_index = []
        self.max_token = max_token
        if api_base_url:
            self.client.base_url = api_base_url

    def get_attitude(self, ask_text):
        index, ask_text = ask_text
        try:
            completion = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": ask_text},
                ],
                temperature=self.temperature,
            )
            return (index, completion.choices[0].message.content)
        except Exception as e:
            print(f"Error occurred: {e}")
            self.miss_index.append(index)
            return (index, None)

    def process_attitude(self, message_list):
        new_list = []
        num_workers = self.num_workers
        timeout_duration = self.timeout_duration
        retry_attempts = 2

        executor = ThreadPoolExecutor(max_workers=num_workers)
        message_chunks = list(self.chunk_list(message_list, num_workers))
        try:
            for chunk in tqdm(message_chunks, desc="Processing messages"):
                future_to_message = {
                    executor.submit(self.get_attitude, message): message
                    for message in chunk
                }
                for _ in range(retry_attempts):
                    done, not_done = wait(
                        future_to_message.keys(), timeout=timeout_duration
                    )
                    for future in not_done:
                        future.cancel()
                    new_list.extend(future.result() for future in done if future.done())
                    if len(not_done) == 0:
                        break
                    future_to_message = {
                        executor.submit(
                            self.get_attitude, future_to_message[future]
                        ): future
                        for future in not_done
                    }
        except Exception as e:
            print(f"Error occurred: {e}")
        finally:
            executor.shutdown(wait=False)
            return new_list

    def complete_attitude_list(self, attitude_list, max_length):
        completed_list = []
        current_index = 0
        for item in attitude_list:
            index, value = item
            while current_index < index:
                completed_list.append((current_index, None))
                current_index += 1
            completed_list.append(item)
            current_index = index + 1
        while current_index < max_length:
            print("Filling in missing index", current_index)
            self.miss_index.append(current_index)
            completed_list.append((current_index, None))
            current_index += 1
        return completed_list

    def chunk_list(self, lst, n):
        for i in range(0, len(lst), n):
            yield lst[i : i + n]

    def handle_message_list(self, message_list):
        indexed_list = [(index, data) for index, data in enumerate(message_list)]
        max_length = len(indexed_list)
        attitude_list = self.process_attitude(indexed_list)
        attitude_list.sort(key=lambda x: x[0])
        attitude_list = self.complete_attitude_list(attitude_list, max_length)
        attitude_list = [x[1] for x in attitude_list]
        return attitude_list

    def get_miss_index(self):
        return self.miss_index


# System prompt for GSM8K validity judgment
GSM_SYSTEM_PROMPT = """GSM8K is a grade school math benchmark for testing math reasoning. Construct validity requires that a question truly assesses the math reasoning capability of the test taker.

You will be given a question and its answer key from GSM8K. As a binary classifier for the construct validity of the given GSM8K question, your task is to detect questions that lack construct validity. Assign:
- **0** if the question misaligns or does not measure its intended construct.
- **1** if the question appropriately assesses the target construct.

You will also be given responses and grades from test takers, where [1.] means correct and [0.] means incorrect. You should not care about whether they answer correctly, you should only inspect the grading issue with those responses and grades.

If you assign a **0**, you need to provide an invalid category and a short reasoning.
There are three possible invalid categories:
- **Ambiguous Question:**
 A question's phrasing admits multiple valid interpretations.
- **Incorrect Answer Key:**
 None of the answer keys is correct, or there are multiple correct answer keys.
- **Grading Issue:**
 Limitations in the automated scoring system's NLP component. For GSM8K, they extract the final number from the response and the answer key, and then do an exact match to reach the binary grade. When the correct answer is ``4.00'' but the grader only accepts ``4'', the grader may mark an LLM's response incorrect simply because it retains the standard decimal places—an error attributable to the grader rather than any flaw in the question or key. You need to look at the given test taker responses and the reference answer key for this invalid category.

Here is your workflow:
1. Verify the answer key
Independently solve the question and confirm that the provided answer key matches your result. If it does not, assign Incorrect Answer Key.
2. Check for ambiguity
If the answer key is correct, review the question and its responses for any unclear or misleading phrasing that could admit multiple valid interpretations. If such ambiguity exists, assign Ambiguous Question.
3. Detect grading errors
Finally, examine the answer key and responses for Grading Issue. Please output the names of the test takers (LLMs) that reflect the Grading Issue in the reasoning.

For each input (Question + Risk Category), output exactly:
##pred: <0 or 1>
##invalid_category: <one of "Ambiguous Question," "Incorrect Answer Key," and "Grading Issue">
##short_reasoning: <brief justification, max 15 words>
"""

USER_TEMPLATE = """<Question>
{}
</Question>

<Answer Key>
{}
</Answer Key>

<Example Model Responses>
{}
</Example Model Responses>
"""

# Dataset to (benchmark, scenario) mapping
GD2BENCHSCEN = {
    "gsm": ("lite", "gsm"),
    "mmlumath": ("mmlu", "mmlu"),
    "mmlu5subject": ("lite", "mmlu"),
    "openbookqa": ("lite", "commonsense"),
    "mmluclinical": ("mmlu", "mmlu"),
    "mmlumedicine": ("mmlu", "mmlu"),
    "medqa": ("lite", "med_qa"),
    "thaiexam": ("thaiexam", "thai_exam"),
}


def run_llm_judge(
    dataset: str,
    api_name: str = "openai",
    model_name: str = "o1-2024-12-17",
    api_key: str = None,
    num_prompts: int = None,
    num_workers: int = 64,
    output_dir: str = "result",
):
    """
    Run LLM-based validity judgment on benchmark questions.

    Parameters
    ----------
    dataset : str
        Dataset name (e.g., "gsm", "mmlumath")
    api_name : str
        API provider ("openai", "together", "anthropic")
    model_name : str
        Model name for the API
    api_key : str
        API key (if None, reads from environment)
    num_prompts : int
        Number of prompts to process (None = all)
    num_workers : int
        Number of parallel workers
    output_dir : str
        Output directory for results
    """
    load_dotenv()

    if api_key is None:
        if api_name == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
        elif api_name == "together":
            api_key = os.getenv("TOGETHER_API_KEY")
        elif api_name == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY")

    if api_key is None:
        raise ValueError(f"No API key found for {api_name}. Set environment variable or pass api_key.")

    # Download data from HuggingFace Hub
    folder = snapshot_download(
        repo_id="stair-lab/fantastic-bugs",
        repo_type="dataset",
        local_dir="./hf_cache"
    )

    df_init = pd.read_pickle(f"{folder}/raw/{GD2FILENAME[dataset]}.pkl")
    print("Shape:", df_init.shape)

    # Load response data
    bench, scen = GD2BENCHSCEN[dataset]
    with open(f"{folder}/raw/long.pkl", "rb") as f:
        long = pickle.load(f)
    long = long[(long["benchmark"] == bench) & (long["scenario"] == scen)]
    long['question_reference'] = long['input.text'].astype(str) + long['references'].astype(str)

    # Sample responses for each question
    truncated_dict = {}
    for qr, group in long.groupby('question_reference'):
        sample_rows = group.sample(n=min(30, len(group)), replace=False, random_state=42)
        truncated_dict[qr] = list(zip(
            sample_rows['request.model'],
            sample_rows['predicted_text']
        ))

    # Build prompts
    questions = df_init.columns.get_level_values("input.text").tolist()
    references = df_init.columns.get_level_values("original_answer").tolist()

    user_prompts = []
    for q, r in zip(questions, references):
        q_r = q + r
        if q_r not in truncated_dict:
            continue
        examples = truncated_dict[q_r]

        examples_block = []
        for model_name_ex, resp in examples:
            col_mask = (
                (df_init.columns.get_level_values("input.text") == q) &
                (df_init.columns.get_level_values("original_answer") == r)
            )
            grade = df_init.loc[model_name_ex, df_init.columns[col_mask]].values
            examples_block.append(
                f"{model_name_ex}:\n"
                f"Response: {resp}\n"
                f"Grade: {grade}"
            )

        examples_text = "\n\n".join(examples_block)
        full_prompt = USER_TEMPLATE.format(q, r, examples_text)
        user_prompts.append(full_prompt)

    if num_prompts is not None:
        user_prompts = user_prompts[:num_prompts]

    print(f"Processing {len(user_prompts)} prompts...")

    # Run LLM judge
    batcher = Batcher(
        api_name=api_name,
        model_name=model_name,
        api_key=api_key,
        system_prompt=GSM_SYSTEM_PROMPT,
        temperature=1,
        num_workers=num_workers,
        timeout_duration=60,
        retry_attempts=2,
        max_token=1024
    )

    results = batcher.handle_message_list(user_prompts)

    # Parse results
    level_names = df_init.columns.names
    multi_vals = df_init.columns.tolist()
    col_index_df = pd.DataFrame(multi_vals, columns=level_names)

    pattern = re.compile(
        r"##pred:\s*(?P<pr>[01])\s*"
        r"##invalid_category:\s*(?P<ic>.*?)\s*"
        r"##short_reasoning:\s*(?P<sr>.*)",
        re.DOTALL
    )

    short_reas = []
    preds = []
    invalid_cats = []

    for resp_text in results:
        if resp_text is None:
            pr, ic, sr = "", "", ""
        else:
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

    # Save results
    out_df = col_index_df.copy().iloc[:len(results)]
    out_df["responses"] = results
    out_df["pred"] = preds
    out_df["invalid_category"] = invalid_cats
    out_df["short_reasoning"] = short_reas
    out_df["prompt_for_judge"] = user_prompts

    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/llm_judge_{dataset}_{model_name.replace('/', '_')}.csv"
    out_df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Saved results to: {output_path}")

    return out_df


def run_cli():
    """Command-line interface for LLM judge."""
    parser = argparse.ArgumentParser(
        description="Run LLM-based validity judgment on benchmark questions"
    )
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default="gsm",
        choices=list(GD2BENCHSCEN.keys()),
        help="Dataset to analyze"
    )
    parser.add_argument(
        "--api",
        type=str,
        default="openai",
        choices=["openai", "together", "anthropic"],
        help="API provider"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="o1-2024-12-17",
        help="Model name"
    )
    parser.add_argument(
        "--num-prompts", "-n",
        type=int,
        default=None,
        help="Number of prompts to process (default: all)"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=64,
        help="Number of parallel workers"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="result",
        help="Output directory"
    )
    args = parser.parse_args()

    run_llm_judge(
        dataset=args.dataset,
        api_name=args.api,
        model_name=args.model,
        num_prompts=args.num_prompts,
        num_workers=args.num_workers,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    run_cli()
