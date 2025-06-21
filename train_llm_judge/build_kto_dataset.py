import argparse
import json
import pandas as pd

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question_batch_serial", type=int, required=True)
    args = parser.parse_args()
    
    CSV_PATH = f"result/train_judge_gsm_iter{args.question_batch_serial}.csv"
    SYSTEM_PROMPTS_PATH = "../api_llm_judge/system_prompts.json"
    OUTPUT_JSON_PATH = f"data/kto_iter{args.question_batch_serial+1}.json"
    
    with open(SYSTEM_PROMPTS_PATH, "r", encoding="utf-8") as f:
        system_prompts = json.load(f)
    system_prompt = system_prompts["gsm"]

    df = pd.read_csv(CSV_PATH)
    records = []
    for _, row in df.iterrows():
        iter_num = int(CSV_PATH[-5])
        messages = [
            {"role": "system",    "content": system_prompt},
            {"role": "user",      "content": row["prompt_for_judge"]},
            {"role": "assistant", "content": row[f"iter{iter_num}_responses"]}
        ]
        pred_col      = row["pred"]
        iter_pred_col = row[f"iter{iter_num}_pred"]
        label = (pred_col == iter_pred_col)
        records.append({
            "messages": messages,
            "label": bool(label)
        })

    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)