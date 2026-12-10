"""Benchmark of hyperparameter optimisers for the yield ANN (manuscript Table 3).

Every optimiser searches the same space (common.BOUNDS, decoded by
common.decode), maximises the same objective (five-fold cross-validated R2
within the training subset only) and gets the same budget: the number of
objective evaluations that COO used with the same seed. The selected
configuration is then fitted on the training subset and scored on the
validation and test subsets, and by leave-one-out cross-validation over all
30 observations (hyperparameters fixed, weights refitted).

Optimisers
  COO     Canine Olfactory Optimization (coo-algorithm 1.1.1), as in analysis.py
  Random  uniform random search in the same box
  Grid    regular grid: 8 x 3 x 7 x 3 = 504 configurations (deterministic)
  TPE     Bayesian optimisation, Tree-structured Parzen Estimator (Optuna)
  GA      genetic algorithm (Optuna NSGA-II sampler, population 16)
  Default untuned scikit-learn defaults (100 ReLU neurons, L2 = 1e-4), no search

Stochastic optimisers are run with seeds 42-46; seed 42 is the analysis seed.
Runtime: about 13 min on two cores. `python benchmark_optimisers.py --summarise-only`
rebuilds Table 3 and the diagnostics from outputs/benchmark_all_runs.csv in seconds.
"""
import sys
from pathlib import Path
_HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))  # so that `common` is found when run from anywhere
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from common import (BOUNDS, OUTDIR, PREDICTORS, TARGET, decode, load_data,
                    make_ann, make_mlr, make_objective, metrics, split_indices)

warnings.filterwarnings("ignore")
SEEDS = [42, 43, 44, 45, 46]


def data():
    df = load_data()
    X = df[PREDICTORS].values.astype(float)
    y = df[TARGET].values.astype(float)
    tr, va, te = split_indices(y)
    return X, y, tr, va, te


def evaluate(cfg, X, y, tr, va, te):
    model = make_ann(*cfg).fit(X[tr], y[tr])
    val = metrics(y[va], model.predict(X[va]))
    test = metrics(y[te], model.predict(X[te]))
    loo = metrics(y, cross_val_predict(make_ann(*cfg), X, y, cv=LeaveOneOut()))
    return dict(val_R2=val["R2"], test_R2=test["R2"], test_RMSE=test["RMSE"],
                LOOCV_Q2=loo["R2"], LOOCV_RMSE=loo["RMSE"])


def run(method, seed, budget=None):
    import optuna
    from coo_algorithm import COO
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y, tr, va, te = data()
    obj = make_objective(X[tr], y[tr])
    t0 = time.time()
    n_eval = 0
    if method == "COO":
        opt = COO(bounds=BOUNDS, n_packs=2, init_pack_size=8, max_iterations=20,
                  surrogate_enabled=False, random_state=seed, verbose=False)
        pos, best, _, diag, _ = opt.optimize(obj)
        cfg, n_eval = decode(pos), diag["exact_evals"]
    elif method == "Random":
        rng = np.random.RandomState(seed)
        lo = np.array([b[0] for b in BOUNDS]); hi = np.array([b[1] for b in BOUNDS])
        best, cfg = -np.inf, None
        for _ in range(budget):
            p = lo + rng.rand(len(BOUNDS)) * (hi - lo)
            v = obj(p)
            if v > best:
                best, cfg = v, decode(p)
        n_eval = budget
    elif method == "Grid":
        best, cfg = -np.inf, None
        for h1 in [2, 4, 6, 8, 10, 12, 14, 16]:
            for h2 in [0, 4, 8]:
                for la in [-4, -3, -2, -1, 0, 1, 2]:
                    for a in [0, 1, 2]:
                        p = np.array([h1, h2, la, a + 0.5])
                        v = obj(p); n_eval += 1
                        if v > best:
                            best, cfg = v, decode(p)
    elif method in ("TPE", "GA"):
        sampler = (optuna.samplers.TPESampler(seed=seed) if method == "TPE"
                   else optuna.samplers.NSGAIISampler(seed=seed, population_size=16))
        study = optuna.create_study(direction="maximize", sampler=sampler)
        names = ["h1", "h2", "log10_alpha", "act"]
        study.optimize(lambda t: obj(np.array([t.suggest_float(n, *b) for n, b in zip(names, BOUNDS)])),
                       n_trials=budget)
        best = study.best_value
        cfg = decode(np.array([study.best_params[n] for n in names]))
        n_eval = budget
    elif method == "Default":
        cfg = ((100,), 1e-4, "relu")
        best, n_eval = obj(np.array([100, 0, -4, 1.5])), 1
    secs = time.time() - t0
    out = dict(method=method, seed=seed, evaluations=n_eval, seconds=round(secs, 1),
               hidden=str(cfg[0]), l2_alpha=cfg[1], activation=cfg[2], train_cv_R2=best)
    out.update(evaluate(cfg, X, y, tr, va, te))
    return out


def summarise(allruns):
    """Table 3 and the diagnostics quoted in the paper, from benchmark_all_runs.csv."""
    from scipy.stats import spearmanr
    order = ["COO", "Random", "Grid", "TPE", "GA", "Default", "MLR"]
    rows = []
    for m in order:
        sub = allruns[allruns.method == m]
        s42 = sub[(sub.seed == 42) | sub.seed.isna()].iloc[0]
        multi = sub.seed.notna().sum() > 1
        q = sub.LOOCV_Q2
        rows.append({
            "Method": m,
            "Selected ANN (seed 42)": "" if m == "MLR" else f"{s42.hidden}, {s42.activation}, L2 = {s42.l2_alpha:.3g}",
            "Evaluations": int(s42.evaluations),
            "Training CV R2": s42.train_cv_R2,
            "Validation R2": s42.val_R2,
            "Test R2": s42.test_R2,
            "LOOCV Q2": s42.LOOCV_Q2,
            "LOOCV Q2 median (range), 5 seeds": (f"{q.median():.2f} ({q.min():.2f} to {q.max():.2f})"
                                                 if multi else ""),
        })
    table3 = pd.DataFrame(rows).round(3)
    table3.to_csv(OUTDIR / "table3_optimiser_benchmark.csv", index=False)
    pd.set_option("display.width", 250)
    print(table3.to_string(index=False))

    tuned = allruns[allruns.method.isin(["COO", "Random", "Grid", "TPE", "GA"])]
    mlr_q2 = float(allruns.loc[allruns.method == "MLR", "LOOCV_Q2"].iloc[0])
    rho_obj = spearmanr(tuned.train_cv_R2, tuned.LOOCV_Q2).correlation
    rho_l2 = spearmanr(tuned.l2_alpha, tuned.LOOCV_Q2).correlation   # rank-based: log not needed
    strong = tuned.l2_alpha >= 1
    diag = pd.Series({
        "tuned_networks": len(tuned),
        "tuned_beating_MLR_LOOCV": int((tuned.LOOCV_Q2 > mlr_q2).sum()),
        "MLR_LOOCV_Q2": round(mlr_q2, 3),
        "spearman_objective_vs_LOOCV": round(rho_obj, 2),
        "spearman_log10_L2_vs_LOOCV": round(rho_l2, 2),
        "n_L2_ge_1": int(strong.sum()),
        "mean_LOOCV_L2_ge_1": round(tuned.LOOCV_Q2[strong].mean(), 2),
        "mean_LOOCV_L2_lt_1": round(tuned.LOOCV_Q2[~strong].mean(), 2),
    })
    beat = tuned[tuned.LOOCV_Q2 > mlr_q2][["method", "seed", "LOOCV_Q2"]]
    diag.to_csv(OUTDIR / "benchmark_diagnostics.csv", header=["value"])
    print(diag.to_string())
    print("tuned networks beating MLR:")
    print(beat.to_string(index=False))


if __name__ == "__main__" and "--summarise-only" in sys.argv:
    summarise(pd.read_csv(OUTDIR / "benchmark_all_runs.csv"))
    sys.exit()

if __name__ == "__main__":
    t_all = time.time()
    coo_runs = Parallel(n_jobs=-1)(delayed(run)("COO", s) for s in SEEDS)
    budget = {r["seed"]: r["evaluations"] for r in coo_runs}
    print("COO evaluation budgets by seed:", budget)
    jobs = [(m, s) for m in ["Random", "TPE", "GA"] for s in SEEDS]
    others = Parallel(n_jobs=-1)(delayed(run)(m, s, budget[s]) for m, s in jobs)
    fixed = [run("Grid", 42), run("Default", 42)]
    allruns = pd.DataFrame(coo_runs + others + fixed)

    # MLR reference (no hyperparameters)
    X, y, tr, va, te = data()
    mlr = make_mlr().fit(X[tr], y[tr])
    loo = metrics(y, cross_val_predict(make_mlr(), X, y, cv=LeaveOneOut()))
    allruns = pd.concat([allruns, pd.DataFrame([dict(
        method="MLR", seed=np.nan, evaluations=0, seconds=np.nan, hidden="", l2_alpha=np.nan,
        activation="", train_cv_R2=np.nan,
        val_R2=metrics(y[va], mlr.predict(X[va]))["R2"],
        test_R2=metrics(y[te], mlr.predict(X[te]))["R2"],
        test_RMSE=metrics(y[te], mlr.predict(X[te]))["RMSE"],
        LOOCV_Q2=loo["R2"], LOOCV_RMSE=loo["RMSE"])])], ignore_index=True)
    allruns.round({c: 6 for c in allruns.columns if c != "l2_alpha"}).to_csv(
        OUTDIR / "benchmark_all_runs.csv", index=False)

    summarise(allruns)
    print(f"total time {time.time() - t_all:.0f} s")
