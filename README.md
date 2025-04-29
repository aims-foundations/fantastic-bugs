```
conda create -n benchmark_revision python=3.10 -y
conda activate benchmark_revision
conda install -c conda-forge google-colab -y
conda install -c conda-forge r-base=4.4 -y
pip install huggingface_hub gspread oauth2client PyOpenSSL rpy2
conda install -c conda-forge r-tidyverse r-ggplot2 -y
```