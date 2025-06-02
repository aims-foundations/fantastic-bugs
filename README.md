# Fantastic Bugs and Where to Find Them in AI Benchmarks




This repository implements the paper Fantastic Bugs and Where to Find Them in AI Benchmarks.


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