# COO-tuned ANN for Sikkim mandarin yield prediction

[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25039523.svg)](https://doi.org/10.5281/zenodo.25039523)
[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25038699.svg)](https://doi.org/10.5281/zenodo.25038699)

Code and data for the paper *"A canine olfactory optimization-tuned artificial
neural network for predicting fruit yield of Sikkim mandarin (Citrus reticulata
Blanco) from fruit-set and fruit-quality traits"* (Dutta, Garai and Misra,
*Applied Fruit Science*, revised version). Every table and figure that comes
from the data is produced by the two scripts here.

## What it does

For 30 treatments of Sikkim mandarin (each value the mean of three trees), fruit
yield per tree (kg) is related to eight predictors: post-bloom fruit set (PBFS),
total soluble solids (TSS), pH, titratable acidity (TA), fruit weight (FW), fruit
diameter (FD), number of seeds per fruit (NS) and pre-harvest fruit set (PHFS).

1. `analysis.py`: descriptive statistics (Table 1), the correlation heat map
   (Fig. 3), an artificial neural network (ANN) tuned with the Canine Olfactory
   Optimization (COO) algorithm and compared with multiple linear regression
   (MLR) on a yield-stratified train / validation / test split (20 / 5 / 5) and
   by leave-one-out cross-validation (LOOCV) (Table 2, Fig. 4), permutation
   importance (Fig. 5) and the TA-versus-NS check (partial correlations, VIF).
2. `benchmark_optimisers.py`: COO against random search, grid search, Bayesian
   optimisation (TPE) and a genetic algorithm (NSGA-II), with the same search
   space, objective and evaluation budget, over five seeds (Table 3).

The tuning objective is the five-fold cross-validated R² **within the training
subset only**; the validation and test subsets are never seen during tuning.

## Main results

COO (seed 42) selected one hidden layer of 7 ReLU neurons with L2 = 26.38
(71 weights and biases).

| Model | Training R² | Validation R² | Test R² | LOOCV Q² | LOOCV RMSE (kg) |
|-------|:-----------:|:-------------:|:-------:|:--------:|:---------------:|
| ANN (COO) | 0.573 | 0.659 | 0.539 | **0.510** | 2.72 |
| MLR       | 0.653 | 0.596 | 0.438 | 0.388 | 3.04 |

Optimiser benchmark (Table 3): with seed 42, COO's network generalised best
(LOOCV Q² 0.51; grid search 0.44; TPE 0.43). Over five seeds, however, no
optimiser reliably found a network that beat MLR: only 5 of 21 tuned networks
did, and COO's median Q² was 0.18 (range −0.27 to 0.51). The training-set
objective was a poor guide to out-of-sample accuracy (Spearman −0.43), while a
strong L2 penalty was a good one (0.56). With 20 training observations, the
selection of ANN hyperparameters is unstable; read the ANN's advantage over MLR
as configuration-dependent.

Fruit diameter and fruit weight were the strongest correlates of yield
(r = 0.73 and 0.70) and the top permutation-importance predictors (about 49%
of the total).

## Repository layout

```
data/data.csv                    input: 30 treatments x 9 variables (see data/README.md)
common.py                        shared set-up: data, split, search space, objective
analysis.py                      Tables 1-2, Figs 3-5, supplementary checks (# %% cells)
benchmark_optimisers.py          Table 3 (about 13 min on two cores)
figures/                         Fig3_..., Fig4_..., Fig5_... (PNG and LZW-compressed TIFF, 600 dpi)
outputs/
  table1_descriptive_statistics.csv
  table2_model_performance.csv
  table3_optimiser_benchmark.csv
  benchmark_all_runs.csv          every optimiser x seed run behind Table 3
  benchmark_diagnostics.csv       numbers quoted in the text about Table 3
  fig3_correlation_matrix.csv     r with significance stars
  fig5_permutation_importance.csv
  supplementary_mlr_partial_vif.csv  partial correlations, standardised MLR coefficients, VIF
  coo_selected_model.csv          selected hyperparameters, seed, iterations
  software_versions.csv           versions used for the run
```

Figs 1 and 2 of the paper (study-area map and flow diagram) are not drawn by
code and are not included.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python analysis.py                         # about 40 s
python benchmark_optimisers.py             # about 13 min
python benchmark_optimisers.py --summarise-only   # rebuild Table 3 from the saved runs
```

`analysis.py` can also be run cell by cell (`# %%` cells) in VS Code or Jupyter.

## Reproducibility

- Seed 42 fixes the split folds, the MLP weight initialisation and the COO search.
- `requirements.txt` pins **scikit-learn 1.8.0** and **coo-algorithm 1.1.1**.
  Other scikit-learn versions can change the L-BFGS fits slightly and, through
  them, the network COO selects (for example 8 instead of 7 neurons). With the
  pinned versions every number in the paper is reproduced exactly (verified with
  Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18, Matplotlib 3.11).
- `coo-algorithm` has newer releases on PyPI. This repository stays on 1.1.1,
  the version behind every published result; a newer release may search
  differently.

## Data and archive

- Dataset (CC BY 4.0): https://doi.org/10.5281/zenodo.25038699
- This code, version used in the paper (v1.1.0, MIT): https://doi.org/10.5281/zenodo.25039523
  (all versions, always resolving to the latest: https://doi.org/10.5281/zenodo.25039522)

## Authors

- Sudip Kumar Dutta, ICAR Research Complex for NEH Region, Sikkim Centre, Gangtok, India. ORCID: https://orcid.org/0000-0002-9534-4150
- Sandip Garai, ICAR-Indian Institute of Agricultural Biotechnology, Ranchi, India. ORCID: https://orcid.org/0000-0002-8721-3361
- Tanuj Misra, Rani Lakshmi Bai Central Agricultural University, Jhansi, India. ORCID: https://orcid.org/0000-0001-8096-0412

## Citation

See `CITATION.cff`. Please cite the paper and, for the optimiser, Garai S, Kanaka
KK, Manik S, Naskar S, Bhadana VP (2026) Canine Olfactory Optimization (COO).
SSRN Preprint, https://doi.org/10.2139/ssrn.6278350.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0 (see `data/README.md`).
