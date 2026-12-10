"""Shared set-up for analysis.py and benchmark_optimisers.py.

Data loading, the yield-stratified train / validation / test split, the ANN
search space and the COO objective live here, so that every optimiser in the
benchmark sees exactly the same data, search space and objective.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42          # seed for the split folds, the MLP weights and COO
MAX_ITER = 4000            # maximum L-BFGS iterations of the MLP

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "data.csv"
FIGDIR = ROOT / "figures"
OUTDIR = ROOT / "outputs"

TARGET = "Yield"
PREDICTORS = ["PBFS", "TSS", "pH", "TA", "FW", "FD", "NS", "PHFS"]
ALLVARS = [TARGET] + PREDICTORS
LABELS = {
    "Yield": "Yield (kg)", "PBFS": "PBFS (%)", "TSS": "TSS (°Brix)",
    "pH": "pH", "TA": "TA (%)", "FW": "FW (g)", "FD": "FD (cm)",
    "NS": "NS", "PHFS": "PHFS (%)",
}

# Search space shared by every optimiser (continuous box, decoded identically):
# hidden layer 1 neurons (2-16), hidden layer 2 neurons (0-8; 0 = one layer),
# log10(L2 penalty) in [-4, 2], activation index -> {tanh, relu, logistic}
BOUNDS = [(2, 16), (0, 8), (-4.0, 2.0), (0, 2.999)]
ACT = ["tanh", "relu", "logistic"]


def load_data():
    raw = pd.read_csv(DATA, index_col=0)
    rename = {
        "Yield (kg)": "Yield", "PBFS (%)": "PBFS", "TSS ?B": "TSS",
        "TSS ˚B": "TSS", "PH": "pH", "ACIDITY (%)": "TA",
        "FW (g)": "FW", "FD (cm)": "FD", "NS": "NS", "PHFS (%)": "PHFS",
    }
    return raw.rename(columns=rename).apply(pd.to_numeric, errors="coerce")


def split_indices(y):
    """Yield-stratified 20 / 5 / 5 split: observations ranked by yield are
    assigned in a repeating cycle of six (positions 3 -> validation,
    6 -> test, the rest -> training)."""
    order = np.argsort(y)
    tr, va, te = [], [], []
    for rank, idx in enumerate(order):
        m = rank % 6
        (va if m == 2 else te if m == 5 else tr).append(idx)
    return np.array(tr), np.array(va), np.array(te)


def decode(pos):
    h1 = max(1, int(round(pos[0])))
    h2 = int(round(pos[1]))
    alpha = float(10 ** pos[2])
    act = ACT[min(len(ACT) - 1, int(pos[3]))]
    hidden = (h1,) if h2 < 1 else (h1, h2)
    return hidden, alpha, act


def make_ann(hidden, alpha, act):
    return Pipeline([
        ("sc", StandardScaler()),
        ("mlp", MLPRegressor(hidden_layer_sizes=hidden, activation=act,
                             solver="lbfgs", alpha=alpha, max_iter=MAX_ITER,
                             random_state=RANDOM_STATE))])


def make_mlr():
    from sklearn.linear_model import LinearRegression
    return Pipeline([("sc", StandardScaler()), ("lr", LinearRegression())])


def make_objective(Xtr, ytr):
    """Five-fold cross-validated R2 within the TRAINING set only.
    The validation and test sets are never seen during optimisation."""
    cvk = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    def objective_cfg(hidden, alpha, act):
        try:
            oof = cross_val_predict(make_ann(hidden, alpha, act), Xtr, ytr, cv=cvk)
            return float(r2_score(ytr, oof))
        except Exception:
            return -1e3

    def objective_pos(pos):
        return objective_cfg(*decode(pos))

    return objective_pos


def metrics(y_true, y_pred):
    return dict(R2=r2_score(y_true, y_pred),
                RMSE=float(np.sqrt(mean_squared_error(y_true, y_pred))),
                MAE=mean_absolute_error(y_true, y_pred))


def n_parameters(n_inputs, hidden):
    """Number of weights and biases of an MLP with one output."""
    sizes = [n_inputs, *hidden, 1]
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))
