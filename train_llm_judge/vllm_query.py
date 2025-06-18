import argparse
import gc
import re
import time
from typing import List
import torch
from vllm import LLM, SamplingParams
import pandas as pd
import json

def chat_with_system_prompts(
    model_name: str,
    system_prompt: str,
    user_prompts: List[str],
) -> List[str]:
    engine = LLM(
        model=model_name,
        dtype="bfloat16",
        tensor_parallel_size=2,
        gpu_memory_utilization=0.95,
    )

    conversations = [
        [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": up}
        ]
        for up in user_prompts
    ]

    sampling_params = SamplingParams(temperature=0.0, max_tokens=1024)

    outputs = engine.chat(
        conversations,
        sampling_params=sampling_params,
    )

    responses = [out.outputs[0].text for out in outputs]

    try:
        engine.destroy_model_parallel()
    except AttributeError:
        pass
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(7)
    print("Finished cleaning up.")

    return responses

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--question_batch_serial", type=int, required=True)
    parser.add_argument("--total_batch", type=int, default=5)
    args = parser.parse_args()
    
    with open("../api_llm_judge/system_prompts.json", "r", encoding="utf-8") as f:
        system_prompts = json.load(f)
    system_prompt = system_prompts["gsm"]

    csv_path = "../api_llm_judge/gpt_judge_gsm_validity_o1-2024-12-17.csv"
    df = pd.read_csv(csv_path)
    total = len(df)
    batch_size = total // args.total_batch
    start = batch_size * args.question_batch_serial
    end = start + batch_size if args.question_batch_serial < args.total_batch - 1 else total
    batch_df = df.iloc[start:end].reset_index(drop=True)
    user_prompts = batch_df['prompt_for_judge'].tolist()

    responses = chat_with_system_prompts(
        model_name=args.model_name_or_path,
        system_prompt=system_prompt,
        user_prompts=user_prompts,
    )
    
    pattern = re.compile(
        r"##pred:\s*(?P<pr>[01])\s*"
        r"##invalid_category:\s*(?P<ic>.*?)\s*"
        r"##short_reasoning:\s*(?P<sr>.*)",
        re.DOTALL
    )

    preds = []
    invalid_cats = []
    short_reas = []
    for resp_text in responses:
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

    out_df = batch_df.copy()
    prefix = f"iter{args.question_batch_serial}_"
    out_df[prefix + "responses"] = responses
    out_df[prefix + "pred"] = preds
    out_df[prefix + "invalid_category"] = invalid_cats
    out_df[prefix + "short_reasoning"] = short_reas
    output_path = f"result/train_judge_gsm_iter{args.question_batch_serial}.csv"
    out_df.to_csv(output_path, index=False)
