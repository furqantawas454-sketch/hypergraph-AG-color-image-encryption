#!/bin/sh
# Reproduces every figure and table of the paper, in order.
set -e
mkdir -p out figs paper/tables
python 00_quick_check.py
python 01_train_activation.py      # writes out/activation.json (the trained theta is already in cipher.py)
python 02_schematics.py
python 03_diffusion.py
python 04_security.py
python 05_robustness.py
python 06_self_attack.py
python 07_figures.py
python 08_analysis_figures.py
python 09_scatter_3d.py
python 10_tables.py
