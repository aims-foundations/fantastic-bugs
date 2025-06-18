CUDA_VISIBLE_DEVICES=5,6 python vllm_query.py --model_name_or_path google/gemma-3-27b-it --question_batch_serial 0

python build_kto_dataset.py --question_batch_serial 0

CUDA_VISIBLE_DEVICES=5,6 llamafactory-cli train kto_iter1.yaml

CUDA_VISIBLE_DEVICES=5,6 llamafactory-cli export merge_iter1.yaml

CUDA_VISIBLE_DEVICES=5,6 python vllm_query.py --model_name_or_path saves/gemma-3-27b/full/iter1 --question_batch_serial 1

python result_analysis.py