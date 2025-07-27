# Fantastic Bugs and Where to Find Them in AI Benchmarks

This repository implements the paper Fantastic Bugs and Where to Find Them in AI Benchmarks.

# Reproducing Results

Figure 4(a)
```
python validity_check.py
cd gen_figures
python gen_sensitivity_figure.py
```

Figure 4(b)
```
python validity_check.py --inspect_testtaker_num
cd gen_figures
python gen_testtaker_num_figure.py
```

Figure 3
```
python validity_check.py --global_dataset syn2plirt
cd gen_figures
python gen_sensitivity_figure.py
```

# Content Validity with LLM Judge

Due to the high cost of employing human annotators, we propose leveraging state-of-the-art large language models (LLMs) as automated judges. Specifically, we submit (a) the question prompt, (b) the official answer key, and (c) five exemplar model responses to the LLM, and the LLM is instructed to classify the question as either valid or invalid. If it deems the question invalid, it further assigns one of three pre-defined invalid categories and provides a concise reasoning. Human experts then review these LLM judgments and iteratively refine the prompt by incorporating the reviewed examples. This procedure is depicted in the following Figure, where we currently utilize only the first three invalid categories.

![image-20250612143357445](https://cdn.jsdelivr.net/gh/yuhengtu/typora_images@master/img/202506121434945.png)
