```
conda create -n benchmark_revision python=3.10 -y
conda activate benchmark_revision
conda install -c conda-forge google-colab -y
conda install -c conda-forge r-base=4.4 -y
pip install huggingface_hub gspread oauth2client PyOpenSSL rpy2
conda install -c conda-forge r-tidyverse r-ggplot2 -y
```

```
conda create --name r_env r-base r-essentials -c conda-forge
conda activate r_env
conda install -c conda-forge \
  r-mokken r-mirt r-tictoc r-naniar \
  r-tidyverse r-janitor r-psych r-performance \
  conda-forge::r-isotree
```