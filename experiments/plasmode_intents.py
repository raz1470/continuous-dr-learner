"""Plasmode comparison of per-group curve estimators on your own data.

Keeps your real rows (group, dose, confounders) and replaces only the outcome with one whose
true curve per group is known, then compares, per group:

  s_learner    one outcome model on [X, group, dose]; a group's curve is its rows' average
               prediction at each dose (no pooling, no debiasing)
  drcurves     fit_dose_response(groups=...), unconstrained
  rearranged   the same fit with monotone="decreasing" (sorting, 0.2.0)
  projected    the same fit, each group's spline projected onto the nearest decreasing spline
               in the fit's own precision metric (prototype of a constrained fit)

Scored on the change from each group's lowest supported dose: RMSE against the truth, band
coverage and width (simultaneous, 95%), and the dose where harm first passes a threshold
(error and spread across replications).

The outcome: a baseline learned from the real outcome on X (cross-fitted), plus a known
per-group curve, plus noise. For a 0/1 outcome (e.g. satisfied = CSAT 4-5) the curve shifts the
probability in percentage points; for a continuous one it adds to the mean and the noise is
resampled real residuals. Every confounder used to build the outcome is in X, so the comparison
is about noise and pooling, not hidden confounding.

Usage:
  python experiments/plasmode_intents.py data.parquet --group intent --dose wait --outcome satisfied \\
      --confounders hour tenure ... [--reps 20] [--max-rows 60000] [--harm 0.06] [--threshold 0.01]
  python experiments/plasmode_intents.py --demo      # synthetic stand-in, to check it runs
Writes results/plasmode_<name>.csv (per group and replication) and prints a summary.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drcurves import fit_dose_response, prepare_X  # noqa: E402
from drcurves.groups import _band  # noqa: E402
from drcurves.models import outcome_model_for  # noqa: E402


# ------------------------------------------------------------------ true curves
def make_truth(df, group, dose, harm, rng, share_null=0.1, share_bump=0.05):
    """A flat-then-falling curve per group: harm at its 95th-percentile dose drawn around ``harm``,
    the bend at a random quantile of its own doses; some groups null, a few non-monotone."""
    specs = {}
    for g, d in df.groupby(group)[dose]:
        lo, hi = np.quantile(d, [0.05, 0.95])
        knee = np.quantile(d, rng.uniform(0.2, 0.7))
        h = 0.0 if rng.random() < share_null else harm * rng.lognormal(0, 0.5)
        kind = "bump" if rng.random() < share_bump else ("null" if h == 0 else "monotone")
        specs[g] = (knee, max(hi - lo, 1e-9), h, kind)

    def f(g, a):
        knee, span, h, kind = specs[g]
        s = 6.0 / span
        sp = np.log1p(np.exp(s * (np.asarray(a, float) - knee))) / s
        out = -h * sp / (np.log1p(np.exp(s * span * 0.7)) / s)
        if kind == "bump":                       # dips then recovers: not monotone
            out = -h * np.exp(-((np.asarray(a, float) - knee) / (0.25 * span)) ** 2)
        return out
    return f, specs


# ------------------------------------------------------------- the estimators
def s_learner(Xn, G, A, Y, grids, binary, seed):
    codes = pd.factorize(G)[0].astype(float)
    F = np.column_stack([codes, Xn, A])
    m = outcome_model_for(binary, [0], random_state=seed).fit(F, Y)
    out = {}
    for g, grid in grids.items():
        rows = F[G == g]
        curve = []
        for a in grid:
            Fa = rows.copy()
            Fa[:, -1] = a
            curve.append(m.predict(Fa).mean())
        out[g] = np.array(curve)
    return out


def projected(model, path, grid, n_draws=300, seed=0):
    """Nearest decreasing spline to a group's fitted spline, in the fit's precision metric;
    returns the curve and draws (each draw projected the same way)."""
    M, idx = model._rows(grid, path)
    K = model.K_
    blocks = len(idx) // K
    S = np.tile(np.eye(K), (1, blocks))                       # total coefficients = sum of blocks
    c_hat = S @ model.coef_[idx]
    cov = S @ model._cov(idx) @ S.T
    H = np.linalg.inv(cov + 1e-10 * np.trace(cov) / K * np.eye(K))
    R = np.linalg.cholesky(H + 1e-12 * np.eye(K)).T
    T = np.zeros((K, K))                                      # c = T @ (c1, d1..d_{K-1}), d >= 0
    T[:, 0] = 1.0
    for k in range(1, K):
        T[k:, k] = -1.0
    lb = np.r_[-np.inf, np.zeros(K - 1)]
    B = model._basis(grid)

    def proj(c):
        return T @ lsq_linear(R @ T, R @ c, bounds=(lb, np.inf)).x
    est = B @ proj(c_hat)
    draws = np.random.default_rng(seed).multivariate_normal(c_hat, cov, n_draws)
    D = np.array([B @ proj(c) for c in draws])
    return est, D


def crossing(grid, change, threshold):
    hit = np.flatnonzero(change <= -threshold)
    return float(grid[hit[0]]) if len(hit) else np.nan


# ---------------------------------------------------------------------- run
def run(df, group, dose, outcome, confounders, reps=20, max_rows=60000, harm=0.06, threshold=0.01,
        seed=0, name="data", n_points=25):
    rng = np.random.default_rng(seed)
    if len(df) > max_rows:                                    # keep every group, shrink big ones
        df = df.groupby(group, group_keys=False).apply(
            lambda d: d.sample(min(len(d), max(30, int(max_rows * len(d) / len(df)))), random_state=seed))
    df = df.reset_index(drop=True)
    y_real = df[outcome].to_numpy(float)
    binary = bool(np.all(np.isin(y_real, (0, 1))))
    X = df[confounders]
    Xn = prepare_X(X)
    G = df[group].astype(str).to_numpy()
    A = df[dose].to_numpy(float)
    from sklearn.model_selection import cross_val_predict
    base = cross_val_predict(outcome_model_for(binary, random_state=seed), Xn, y_real, cv=5)
    resid = y_real - base
    f, specs = make_truth(df, group, dose, harm, rng)
    shift = np.empty(len(df))
    for g in np.unique(G):
        shift[G == g] = f(g, A[G == g])
    print(f"{len(df)} rows, {len(specs)} groups (median {int(np.median(df[group].value_counts()))} rows), "
          f"{'binary' if binary else 'continuous'} outcome", flush=True)

    rows = []
    for rep in range(reps):
        t0 = time.time()
        r = np.random.default_rng(seed + 1 + rep)
        if binary:
            Y = (r.random(len(df)) < np.clip(base + shift, 0.01, 0.99)).astype(float)
        else:
            Y = base + shift + r.choice(resid, len(df), replace=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = fit_dose_response(X, A, Y, groups=df[[group]], random_state=rep)
        grids = {g: m.grid((g,), n_points) for g in specs}
        sl = s_learner(Xn, G, A, Y, grids, binary, rep)
        for g, grid in grids.items():
            if binary:
                p = base[G == g][:, None]
                truth = np.clip(p + f(g, grid)[None, :], 0.01, 0.99).mean(axis=0)
            else:
                truth = base[G == g].mean() + f(g, grid)
            t_ch = truth - truth[0]
            t_cut = crossing(grid, t_ch, threshold)
            est = {}
            for meth, mono in [("drcurves", False), ("rearranged", "decreasing")]:
                e, _ = m.curve(grid, (g,), monotone=mono)
                D = m.draws(grid, (g,), 2000, seed=rep, monotone=mono)
                est[meth] = (e, D)
            est["projected"] = projected(m, (g,), grid, seed=rep)
            est["s_learner"] = (sl[g], None)
            for meth, (e, D) in est.items():
                ch = e - e[0]
                rec = {"rep": rep, "group": g, "n": int((G == g).sum()), "kind": specs[g][3],
                       "method": meth, "rmse": float(np.sqrt(np.mean((ch - t_ch) ** 2))),
                       "true_cut": t_cut, "cut": crossing(grid, ch, threshold)}
                if D is not None:
                    lo, hi = _band(ch, D - D[:, [0]], 0.95, True)
                    rec["covered"] = float(np.all((lo[1:] <= t_ch[1:] + 1e-12) & (t_ch[1:] <= hi[1:] + 1e-12)))
                    rec["width"] = float(np.mean(hi - lo))
                rows.append(rec)
        print(f"replication {rep + 1}/{reps} ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    out = ROOT / "results" / f"plasmode_{name}.csv"
    res.to_csv(out, index=False)
    summarise(res)
    print(f"\nPer group and replication: {out}")
    return res


def summarise(res):
    res = res.copy()
    res["size"] = pd.qcut(res.n, 3, labels=["small", "medium", "large"], duplicates="drop")
    res["cut_err"] = (res.cut - res.true_cut).abs()
    mono = res[res.kind != "bump"]
    tab = mono.groupby(["size", "method"], observed=True).agg(
        rmse=("rmse", "median"), coverage=("covered", "mean"), width=("width", "median"),
        cut_error=("cut_err", "median"))
    spread = (mono.groupby(["size", "method", "group"], observed=True).cut.std()
              .groupby(["size", "method"], observed=True).median().rename("cut_spread"))
    print("\nMonotone and null groups (median over groups and replications):")
    print(tab.join(spread).round(4).to_string())
    bump = res[res.kind == "bump"]
    if len(bump):
        print("\nNon-monotone groups (a constraint should hurt here):")
        print(bump.groupby("method").rmse.median().round(4).to_string())


def demo_data(n_groups=40, seed=0):
    """Synthetic stand-in: skewed group sizes, waits that depend on confounders and group."""
    rng = np.random.default_rng(seed)
    sizes = np.clip(rng.lognormal(np.log(150), 1.0, n_groups).astype(int), 30, 2000)
    parts = []
    for g, n in enumerate(sizes):
        x = rng.normal(size=(n, 3))
        hour = rng.integers(8, 22, n)
        wait = np.exp(0.8 + 0.3 * rng.normal() + 0.3 * x[:, 0] + 0.02 * (hour - 15) ** 2 / 10
                      + 0.5 * rng.normal(size=n))
        p = 1 / (1 + np.exp(-(1.0 + 0.5 * x[:, 0] - 0.4 * x[:, 1])))
        parts.append(pd.DataFrame({"intent": f"intent_{g:03d}", "wait": wait, "hour": hour,
                                   "x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2],
                                   "satisfied": (rng.random(n) < p).astype(int)}))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="?")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--group", default="intent")
    ap.add_argument("--dose", default="wait")
    ap.add_argument("--outcome", default="satisfied")
    ap.add_argument("--confounders", nargs="+")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--max-rows", type=int, default=60000)
    ap.add_argument("--harm", type=float, default=0.06, help="typical harm at the long end (outcome units)")
    ap.add_argument("--threshold", type=float, default=0.01, help="harm level for the cut-off")
    a = ap.parse_args()
    if a.demo:
        run(demo_data(), "intent", "wait", "satisfied", ["hour", "x0", "x1", "x2"], reps=a.reps,
            max_rows=a.max_rows, harm=a.harm, threshold=a.threshold, name=f"demo_harm{a.harm:g}")
    else:
        df = pd.read_parquet(a.data) if a.data.endswith(".parquet") else pd.read_csv(a.data)
        run(df, a.group, a.dose, a.outcome, a.confounders, reps=a.reps, max_rows=a.max_rows,
            harm=a.harm, threshold=a.threshold, name=Path(a.data).stem)
