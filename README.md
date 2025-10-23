# Fantastic Bugs and Where to Find Them in AI Benchmarks

This repository implements the paper Fantastic Bugs and Where to Find Them in AI Benchmarks.

# Reproducing Results

Set up environment
```
conda create -n fantastic-bugs python=3.10 -y
conda activate fantastic-bugs
pip install -r requirements.txt
```

Figure 1(a) & Figure 4
```
python validity_check.py
cd gen_figures
python gen_sensitivity_figure.py
```

Figure 1(b)
```
python validity_check.py --global_dataset syn2plirt
cd gen_figures
python gen_sensitivity_figure.py --global_dataset syn2plirt
```

Figure 5(a)
```
python validity_check.py --inspect_testtaker_num
cd gen_figures
python gen_testtaker_num_figure.py
```

Figure 5(b)
```
python validity_check.py --inspect_creator_organization
cd gen_figures
python gen_creator_organization_figure.py
```

Figure 5(c)
```
python validity_check.py --inspect_num_parameters
cd gen_figures
python gen_creator_organization_figure.py
```