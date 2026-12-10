# %% [markdown]
# Modelling fruit yield of Sikkim mandarin (Citrus reticulata Blanco) from
# fruit-set and fruit-quality traits.
#
# The ANN hyperparameters are optimised with the Canine Olfactory Optimization
# (COO) metaheuristic (Garai et al. 2026; PyPI package coo-algorithm 1.1.1).
# Performance is reported on an independent train / validation / test
# partition and by leave-one-out cross-validation (LOOCV), and compared with
# multiple linear regression (MLR).
#
# Figure and table numbers follow the revised manuscript:
#   Table 1  descriptive statistics          Fig. 3  correlation heat map
#   Table 2  ANN vs MLR performance          Fig. 4  observed vs predicted
#   Table 3  optimiser benchmark (benchmark_optimisers.py)
#                                            Fig. 5  permutation importance
# (Figs 1 and 2, the study-area map and the flow diagram, are not drawn by code.)
#
# Run as a script (python analysis.py) or cell by cell (# %% cells).

# %% Imports and global settings
import sys
from pathlib import Path
_HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))  # so that `common` is found when run from anywhere
import platform
import warnings
from importlib.metadata import version

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from coo_algorithm import COO

from common import (ALLVARS, BOUNDS, FIGDIR, LABELS, MAX_ITER, OUTDIR,
                    PREDICTORS, RANDOM_STATE, TARGET, decode, load_data,
                    make_ann, make_mlr, make_objective, metrics, n_parameters,
                    split_indices)

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)
FIGDIR.mkdir(exist_ok=True)
OUTDIR.mkdir(exist_ok=True)

# The published results were produced with these versions (requirements.txt).
# Other versions of scikit-learn can change the L-BFGS fits slightly and, through
# them, the configuration that COO selects.
PINNED = {"scikit-learn": "1.8.0", "coo-algorithm": "1.1.1"}
for pkg, ver in PINNED.items():
    if version(pkg) != ver:
        print(f"WARNING: {pkg} {version(pkg)} installed; results in the paper "
              f"used {ver}. Install requirements.txt to reproduce them exactly.")

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "axes.linewidth": 0.8,
    "savefig.dpi": 600,
    "figure.dpi": 120,
})
TIFF_KW = {"pil_kwargs": {"compression": "tiff_lzw"}}


def save(fig, stem):
    fig.savefig(FIGDIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(FIGDIR / f"{stem}.tiff", bbox_inches="tight", **TIFF_KW)


# %% Load data
df = load_data()
print("Observations:", df.shape[0], "| Variables:", df.shape[1],
      "| Missing:", int(df.isna().sum().sum()))

# %% Table 1 - descriptive statistics
desc = pd.DataFrame({
    "Mean": df[ALLVARS].mean(), "SD": df[ALLVARS].std(ddof=1),
    "Min": df[ALLVARS].min(), "Max": df[ALLVARS].max(),
})
desc["CV (%)"] = 100 * desc["SD"] / desc["Mean"]
desc.insert(0, "Variable", [LABELS[v] for v in desc.index])
desc = desc.round(2).reset_index(drop=True)
desc.to_csv(OUTDIR / "table1_descriptive_statistics.csv", index=False)
print(desc.to_string(index=False))


# %% Correlation matrix with significance stars (data behind Fig. 3)
def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


corr = df[ALLVARS].corr(method="pearson")
pmat = pd.DataFrame(
    [[stats.pearsonr(df[i], df[j])[1] for j in ALLVARS] for i in ALLVARS],
    index=ALLVARS, columns=ALLVARS)
cm = pd.DataFrame(index=ALLVARS, columns=ALLVARS, dtype=object)
for i in ALLVARS:
    for j in ALLVARS:
        cm.loc[i, j] = "1" if i == j else f"{corr.loc[i, j]:.2f}{stars(pmat.loc[i, j])}"
cm.index = [LABELS[v] for v in cm.index]
cm.columns = [LABELS[v] for v in cm.columns]
cm.to_csv(OUTDIR / "fig3_correlation_matrix.csv")

# %% Fig. 3 - lower-triangular correlation heat map with significance stars
# Methods:
# 1. Pearson correlation between every pair of the nine variables (n = 30 treatment means).
# 2. Two-tailed p-value of each coefficient; symbols *** p < 0.001, ** p < 0.01, * p < 0.05, ns otherwise.
# 3. Colour shows r on a diverging scale centred on zero; only the lower triangle is drawn.
n = len(ALLVARS)
M = corr.values.copy()
mask = np.triu(np.ones_like(M, dtype=bool), k=0)   # hide diagonal + upper triangle
Mm = np.ma.masked_where(mask, M)
fig, ax = plt.subplots(figsize=(6.8, 6.0))
cmap = plt.cm.RdBu_r.copy()
cmap.set_bad("white")
im = ax.imshow(Mm, cmap=cmap, vmin=-1, vmax=1, aspect="equal")
labs = [LABELS[v] for v in ALLVARS]
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(labs, rotation=45, ha="right")
ax.set_yticklabels(labs)
for i in range(n):
    for j in range(n):
        if not mask[i, j]:
            s = stars(pmat.iloc[i, j])
            ax.text(j, i, s if s else "ns", ha="center", va="center",
                    color="white" if abs(M[i, j]) > 0.6 else "black", fontsize=9)
ax.set_xticks(np.arange(-.5, n, 1), minor=True)
ax.set_yticks(np.arange(-.5, n, 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.0)
ax.tick_params(which="minor", length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Pearson's correlation coefficient (r)", rotation=90)
cbar.outline.set_linewidth(0.8)
ax.text(0.70, 0.40,
        "Significance\n*** p < 0.001\n**  p < 0.01\n*   p < 0.05\nns  not significant",
        transform=ax.transAxes, fontsize=10, va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.6", lw=0.8))
fig.tight_layout()
save(fig, "Fig3_correlation_heatmap")
plt.close(fig)

# %% Train / validation / test partition (yield-stratified, 20 / 5 / 5)
X = df[PREDICTORS].values.astype(float)
y = df[TARGET].values.astype(float)
idx_tr, idx_va, idx_te = split_indices(y)
setname = np.empty(len(y), dtype=object)
setname[idx_tr], setname[idx_va], setname[idx_te] = "Training", "Validation", "Test"
Xtr, ytr = X[idx_tr], y[idx_tr]
Xva, yva = X[idx_va], y[idx_va]
Xte, yte = X[idx_te], y[idx_te]
print(f"Partition: training {len(idx_tr)}, validation {len(idx_va)}, test {len(idx_te)}")

# %% COO-optimised ANN (objective: 5-fold CV R2 within the training set only)
coo_objective = make_objective(Xtr, ytr)
optimizer = COO(bounds=BOUNDS, n_packs=2, init_pack_size=8, max_iterations=20,
                surrogate_enabled=False, random_state=RANDOM_STATE, verbose=False)
best_pos, best_fit, conv_hist, diag, _ = optimizer.optimize(coo_objective)
best_hidden, best_alpha, best_act = decode(best_pos)
n_par = n_parameters(len(PREDICTORS), best_hidden)
print(f"COO best: hidden={best_hidden}, L2={best_alpha:.4f}, activation={best_act}, "
      f"{n_par} weights and biases")
print(f"  training 5-fold CV R2 (objective) = {best_fit:.4f} | "
      f"objective evaluations = {diag['exact_evals']}, iterations = {diag['iterations']}")

ann = make_ann(best_hidden, best_alpha, best_act).fit(Xtr, ytr)
mlr = make_mlr().fit(Xtr, ytr)

# %% Table 2 - performance on training / validation / test and LOOCV
# LOOCV refits the weights 30 times with the hyperparameters fixed at the COO
# choice (they are not re-tuned inside each fold).
loo = LeaveOneOut()
rows = {}
for name, model, proto in [("ANN", ann, lambda: make_ann(best_hidden, best_alpha, best_act)),
                           ("MLR", mlr, make_mlr)]:
    rows[(name, "Training")] = metrics(ytr, model.predict(Xtr))
    rows[(name, "Validation")] = metrics(yva, model.predict(Xva))
    rows[(name, "Test")] = metrics(yte, model.predict(Xte))
    rows[(name, "LOOCV (all data)")] = metrics(y, cross_val_predict(proto(), X, y, cv=loo))
perf = pd.DataFrame(rows).T[["R2", "RMSE", "MAE"]].round(3)
perf.index = pd.MultiIndex.from_tuples(perf.index, names=["Model", "Subset"])
perf.to_csv(OUTDIR / "table2_model_performance.csv")
print(perf.to_string())

ann_pred_all = ann.predict(X)
mlr_pred_all = mlr.predict(X)

# %% Fig. 4 - observed vs predicted, coloured by data subset
# Methods:
# 1. Yield-stratified split of the 30 treatment means into training, validation and test subsets.
# 2. COO-tuned ANN and MLR fitted on the training subset only.
# 3. Predictions for all observations; training points are in-sample, validation and test out-of-sample.
# 4. Dashed line is the 1:1 line; the panel text gives R2 on the test subset.
set_colors = {"Training": "#1f77b4", "Validation": "#ff7f0e", "Test": "#d62728"}
fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.9))
lo = min(y.min(), ann_pred_all.min(), mlr_pred_all.min()) - 1
hi = max(y.max(), ann_pred_all.max(), mlr_pred_all.max()) + 1
for ax, tag, pred, name in [(axes[0], "(a)", ann_pred_all, "ANN"),
                            (axes[1], "(b)", mlr_pred_all, "MLR")]:
    for s in ["Training", "Validation", "Test"]:
        m = setname == s
        ax.scatter(y[m], pred[m], s=48, c=set_colors[s], edgecolors="black",
                   linewidths=0.6, alpha=0.9, label=s, zorder=3)
    ax.plot([lo, hi], [lo, hi], "--", color="0.35", linewidth=1.0, zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed yield (kg)")
    ax.set_ylabel("Predicted yield (kg)")
    ax.text(0.04, 0.95, tag, transform=ax.transAxes, fontweight="bold", va="top")
    m_te = setname == "Test"
    r2te = r2_score(y[m_te], pred[m_te])
    ax.text(0.96, 0.06, f"{name}\nTest $R^2$ = {r2te:.2f}", transform=ax.transAxes,
            ha="right", va="bottom")
    ax.set_aspect("equal", adjustable="box")
axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), frameon=False,
               handletextpad=0.3, borderpad=0.2)
fig.tight_layout()
save(fig, "Fig4_observed_vs_predicted")
plt.close(fig)

# %% Permutation importance from the COO-optimised ANN, refitted on all data
best_ann_full = make_ann(best_hidden, best_alpha, best_act).fit(X, y)
perm = permutation_importance(best_ann_full, X, y, n_repeats=200,
                              random_state=RANDOM_STATE, scoring="r2")
imp = pd.DataFrame({"Predictor": [LABELS[p] for p in PREDICTORS],
                    "Importance": perm.importances_mean,
                    "SD": perm.importances_std}
                   ).sort_values("Importance", ascending=False).reset_index(drop=True)
pos_imp = imp["Importance"].clip(lower=0)
imp["Relative (%)"] = (100 * pos_imp / pos_imp.sum()).round(1)
imp.round(4).to_csv(OUTDIR / "fig5_permutation_importance.csv", index=False)
print(imp.to_string(index=False))

# %% Fig. 5 - permutation importance, colour graded by importance
# Methods:
# 1. COO-tuned ANN refitted on all 30 treatment means.
# 2. Each predictor permuted 200 times; importance is the mean decrease in R2.
# 3. Error bars are one standard deviation across the 200 permutations.
order_imp = imp.sort_values("Importance")
vals = order_imp["Importance"].values
norm = mpl.colors.Normalize(vmin=vals.min(), vmax=vals.max())
colors = plt.cm.viridis(norm(vals))
fig, ax = plt.subplots(figsize=(6.8, 4.5))
ax.barh(order_imp["Predictor"], vals, xerr=order_imp["SD"], color=colors,
        edgecolor="black", linewidth=0.6,
        error_kw=dict(ecolor="0.25", lw=0.8, capsize=3))
ax.set_xlabel("Permutation importance (mean decrease in $R^2$)")
ax.axvline(0, color="black", linewidth=0.8)
sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
sm.set_array([])
cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("Importance", rotation=90)
cb.outline.set_linewidth(0.8)
fig.tight_layout()
save(fig, "Fig5_permutation_importance")
plt.close(fig)

# %% Supplementary check for the TA vs NS question: standardised MLR coefficients,
# variance inflation factors and partial correlations with yield (all 30 means)
Z = (df[PREDICTORS] - df[PREDICTORS].mean()) / df[PREDICTORS].std(ddof=1)
zy = (y - y.mean()) / y.std(ddof=1)
A = np.column_stack([np.ones(len(zy)), Z.values])
beta = np.linalg.lstsq(A, zy, rcond=None)[0][1:]
Rinv = np.linalg.inv(np.corrcoef(Z.values, rowvar=False))
vif = np.diag(Rinv)
Rall = np.linalg.inv(np.corrcoef(np.column_stack([y, df[PREDICTORS].values]), rowvar=False))
partial = [-Rall[0, k + 1] / np.sqrt(Rall[0, 0] * Rall[k + 1, k + 1]) for k in range(len(PREDICTORS))]
supp = pd.DataFrame({"Predictor": [LABELS[p] for p in PREDICTORS],
                     "r_with_yield": [corr.loc[TARGET, p] for p in PREDICTORS],
                     "partial_r_with_yield": partial,
                     "standardised_MLR_coefficient": beta,
                     "VIF": vif}).round(4)
supp.to_csv(OUTDIR / "supplementary_mlr_partial_vif.csv", index=False)
print(supp.to_string(index=False))

# %% Save the selected model and the software environment
pd.Series({
    "hidden_layers": str(best_hidden), "l2_alpha": round(best_alpha, 4),
    "activation": best_act, "solver": "lbfgs", "max_iter": MAX_ITER,
    "random_state": RANDOM_STATE, "n_weights_and_biases": n_par,
    "train_cv_R2_objective": round(best_fit, 4),
    "objective_evaluations": diag["exact_evals"], "iterations": diag["iterations"],
}).to_csv(OUTDIR / "coo_selected_model.csv", header=["value"])
env = {"python": platform.python_version()}
for pkg in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "coo-algorithm", "optuna"]:
    try:
        env[pkg] = version(pkg)
    except Exception:          # optuna is needed only by benchmark_optimisers.py
        env[pkg] = "not installed"
pd.Series(env).to_csv(OUTDIR / "software_versions.csv", header=["version"])

print("\n================ SUMMARY FOR MANUSCRIPT ================")
print(f"n = {df.shape[0]} (train {len(idx_tr)} / val {len(idx_va)} / test {len(idx_te)})")
print(f"COO-selected ANN: hidden={best_hidden}, activation={best_act}, L2={best_alpha:.2f}")
for (mdl, sub), row in perf.iterrows():
    print(f"  {mdl:3s} {sub:16s} R2={row['R2']:.3f} RMSE={row['RMSE']:.3f} MAE={row['MAE']:.3f}")
print("Software:", env)
print("=======================================================")
