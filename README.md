# Fantastic Bugs and Where to Find Them in AI Benchmarks

This repository implements the paper Fantastic Bugs and Where to Find Them in AI Benchmarks.



# Content Validity with LLM Judge

Due to the high cost of employing human annotators, we propose leveraging state-of-the-art large language models (LLMs) as automated judges. Specifically, we submit (a) the question prompt, (b) the official answer key, and (c) five exemplar model responses to the LLM, and the LLM is instructed to classify the question as either valid or invalid. If it deems the question invalid, it further assigns one of three pre-defined invalid categories and provides a concise reasoning. Human experts then review these LLM judgments and iteratively refine the prompt by incorporating the reviewed examples. This procedure is depicted in the following Figure, where we currently utilize only the first three invalid categories.

![image-20250612143357445](https://cdn.jsdelivr.net/gh/yuhengtu/typora_images@master/img/202506121434945.png)



# Additional Analysis

We recommend you to run `strategies_for_benchmarks_revision.ipynb` in Google Colab and all the R scripts on your local machine with RStudio, because we found it hard to set up the environment on Ubuntu servers. You can use `install.packages("xx")` to install R packages.


To reproduce Figure 4(a), go to `bad_item_gsm` folder:
```
python get_long_table.py
# run index_pipeline_v0.Rmd
python plot.py
```


To reproduce Figure 4(b), go to `bad_item_precision_vs_testtaker` folder:
```
# run precision_vs_testtaker.Rmd
python plot.py
```


To reproduce Figure 3, go to `bad_item_synthetic_2PL_data_tetrachoric_cannot_detect` folder:
```
python gen_data.py
# run 2PL_data_tetrachoric_cannot_detect.Rmd
python plot.py
```


To reproduce Figure 8, go to `bad_item_precision_vs_testtaker_synthetic` folder:
```
python generate_synthetic_data.py
# run precision_vs_testtaker.Rmd
python plot.py
```