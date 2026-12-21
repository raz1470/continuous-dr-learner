"""Diagnostics for a fitted dose-response model: can I trust this curve?

- :func:`balance`: does weighting remove the link between each confounder and the dose?
- :func:`overlap_by_dose`: where along the dose is the curve supported by the data?
- :func:`nuisance_fit`: how well do the outcome and dose models fit, and is the dose
  model's density calibrated?
- :func:`confounder_map`: which variables drive the dose, the outcome, or both?
- :func:`placebo_outcome`: does the dose "affect" something it cannot?
- :func:`stability_check`: does the curve move with the random seed?
- :func:`report`: the fitted-model checks as pass / warn.

``fit_dose_response`` attaches each as a method (``model.balance()``, ``model.report()``, ...).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .nuisance import capped_weights

# Conventions, not derived limits: 0.1 is the usual balance threshold for weighting estimators
# (Austin 2009); an effective sample size under 30% of n (10% in a dose band) means a few units
# carry the estimate.
BALANCE_THRESHOLD = 0.1
ESS_WARN, ESS_FAIL = 0.3, 0.1


def _capped_weights(model):
    return capped_weights(model.nuisances_, model._diag_data[2])


def _demean(v, w, g):
    """v minus its (weighted) mean within each group g (or overall)."""
    if g is None:
        return v - np.sum(w * v) / np.sum(w)
    df = pd.DataFrame({"g": g, "wv": w * v, "w": w})
    s = df.groupby("g")[["wv", "w"]].transform("sum")
    return v - (s.wv / s.w).to_numpy()


def _wcorr(x, a, w, g):
    xc, ac = _demean(x, w, g), _demean(a, w, g)
    den = np.sqrt(np.sum(w * xc ** 2) * np.sum(w * ac ** 2))
    return float(np.sum(w * xc * ac) / den) if den > 0 else 0.0


def _weta(x, a, w, g):
    """Weighted correlation ratio of the dose on a category, bias-corrected (epsilon-squared).

    The raw ratio rises with the number of levels even when the category is noise
    (about sqrt(k / n)); epsilon-squared subtracts that, using the weights' effective n.
    """
    ac = _demean(a, w, g)
    df = pd.DataFrame({"x": x, "wa": w * ac, "w": w})
    s = df.groupby("x")[["wa", "w"]].transform("sum")
    fitted = (s.wa / s.w).to_numpy()
    tot = np.sum(w * ac ** 2)
    if tot <= 0:
        return 0.0
    eta2 = np.sum(w * fitted ** 2) / tot
    k = df.x.nunique()
    n_eff = w.sum() ** 2 / np.sum(w ** 2)
    if n_eff <= k:
        return float("nan")
    eps2 = 1 - (1 - eta2) * (n_eff - 1) / (n_eff - k)
    return float(np.sqrt(max(eps2, 0.0)))


def balance(model, threshold=BALANCE_THRESHOLD):
    """Association between each confounder and the dose, before and after weighting.

    For a numeric confounder, the (weighted) Pearson correlation with the
    dose; for a categorical one, the correlation ratio (how much of the dose's
    spread the categories explain, 0 to 1), corrected for the number of
    levels so that a many-level category of pure noise scores near 0. With groups, both are computed
    within groups, matching the within-group weights. The weights are the
    capped ``varpi / pi`` the pseudo-outcomes use. After weighting, every
    value should be near zero; above ``threshold`` (0.1 by convention) the
    weights have not removed that confounder's link to the dose, and the
    curve leans on the outcome model to correct for it. The cap on the
    weights usually leaves some imbalance: that is the trade the doubly
    robust estimator makes, not by itself a sign of a wrong curve.

    Parameters
    ----------
    model : HierarchicalDoseResponse
        From :func:`fit_dose_response`.
    threshold : float, default 0.1
        Flag above this absolute value.

    Returns
    -------
    pandas.DataFrame
        ``feature``, ``kind``, ``before``, ``after``, ``imbalanced``; sorted by
        ``|after|``, worst first.
    """
    A, leaf, _ = model._diag_data
    X, names, cat = model._X_diag, model._feature_names, set(model._cat_cols)
    w, _ = _capped_weights(model)
    ones = np.ones(len(A))
    rows = []
    for j, name in enumerate(names):
        if leaf is not None and name.startswith("_group:"):
            continue                       # constant within groups: nothing to balance
        x = X[:, j]
        ok = np.isfinite(x)
        if not ok.any() or np.ptp(x[ok]) == 0:
            continue
        g = None if leaf is None else leaf[ok]
        if j in cat:
            kind, f = "categorical", _weta
        else:
            kind, f = "numeric", _wcorr
        before, after = f(x[ok], A[ok], ones[ok], g), f(x[ok], A[ok], w[ok], g)
        rows.append((name, kind, before, after, bool(abs(after) > threshold)))
    df = pd.DataFrame(rows, columns=["feature", "kind", "before", "after", "imbalanced"])
    return df.reindex(df.after.abs().sort_values(ascending=False).index).reset_index(drop=True)


def overlap_by_dose(model, n_bins=10):
    """Effective sample size of the weights within each band of doses.

    The overall effective sample size hides where support runs out, which is
    usually at the ends of the dose range. A band whose ``ess_share`` is low
    rests on a few heavily weighted units: read the curve there with care.

    Parameters
    ----------
    model : HierarchicalDoseResponse
        From :func:`fit_dose_response`.
    n_bins : int, default 10
        Bands of equal count (dose quantiles).

    Returns
    -------
    pandas.DataFrame
        ``lo``, ``hi``, ``n``, ``ess_share`` (effective sample size of the
        capped weights over n), ``share_capped`` and ``max_weight`` (capped,
        over the median weight).
    """
    A = model._diag_data[0]
    w, capped = _capped_weights(model)
    edges = np.unique(np.quantile(A, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, A, side="right") - 1, 0, len(edges) - 2)
    med = np.median(w)
    rows = []
    for k in range(len(edges) - 1):
        wk = w[b == k]
        if len(wk) == 0:
            continue
        rows.append((edges[k], edges[k + 1], len(wk), wk.sum() ** 2 / (wk ** 2).sum() / len(wk),
                     float(np.mean(capped[b == k])), float(wk.max() / med)))
    return pd.DataFrame(rows, columns=["lo", "hi", "n", "ess_share", "share_capped", "max_weight"])


def nuisance_fit(model):
    """Out-of-fold fit of the outcome and dose models, and the dose model's calibration.

    Parameters
    ----------
    model : HierarchicalDoseResponse
        From :func:`fit_dose_response`.

    Returns
    -------
    dict
        ``outcome_r2``: out-of-fold R-squared of E[Y | X, A]. ``dose_r2``:
        out-of-fold R-squared of E[A | X] (a high value means the confounders
        leave little variation in the dose: weak overlap). ``pit_ks``: the
        Kolmogorov-Smirnov distance of the out-of-fold PIT values from uniform
        (0 = a calibrated density). ``pit_ks_limit``: the larger of 0.05 (a
        miscalibration worth caring about) and the 1% critical value
        1.63 / sqrt(n) (what noise alone produces); above it, the density,
        and so the weights, are off. ``pit_tails``: share of rows in the outer 2.5% of
        their predicted density on each side (about 0.025 each if calibrated;
        more means the density's tails are too thin and those rows get
        inflated weights). The last three are None for dose models other
        than :class:`GPS`.
    """
    nuis, Y, A = model.nuisances_, model._Y, model._diag_data[0]

    def r2(y, p):
        return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    out = {"outcome_r2": r2(Y, nuis.mu), "dose_r2": None, "pit_ks": None, "pit_ks_limit": None,
           "pit_tails": None}
    if nuis.a_hat is not None:
        from scipy.stats import kstest
        out["dose_r2"] = r2(A, nuis.a_hat)
        out["pit_ks"] = float(kstest(nuis.pit, "uniform").statistic)
        out["pit_ks_limit"] = float(max(0.05, 1.63 / np.sqrt(len(A))))
        out["pit_tails"] = (float(np.mean(nuis.pit < 0.025)), float(np.mean(nuis.pit > 0.975)))
    return out


def confounder_map(X, A, Y, names=None, categorical_features=None, threshold=0.01, n_repeats=3,
                   n_jobs=None, random_state=0, binary=None):
    """Permutation importance of each variable for the dose and for the outcome.

    Fits the default models for E[A | X] and E[Y | X, A] on half the rows and
    measures, on the other half, how much R-squared drops when each variable
    is shuffled. Read the two together:

    - important for both: a confounder that matters. Check it is measured well.
    - important for the dose only: close to an instrument. Adjusting for it
      adds variance and can amplify bias from anything unmeasured; consider
      dropping it.
    - important for the outcome only: keep it, it makes the curve more precise.

    Importance is predictive, not causal: a variable can matter here because
    it stands in for something correlated with it.

    Parameters
    ----------
    X : array-like
        Confounders (numeric; see :func:`prepare_X`).
    A, Y : array-like
        Dose and outcome.
    names : list of str, optional
        Feature names.
    categorical_features : list of int, optional
        Categorical columns for the default models.
    threshold : float, default 0.01
        R-squared drop above which a variable counts as important.
    n_repeats : int, default 3
        Shuffles per variable.
    n_jobs : int, optional
        Parallel jobs.
    random_state : int, default 0
        Seed.
    binary : bool, optional
        Use a classifier for a 0/1 outcome; default: detect it.

    Returns
    -------
    pandas.DataFrame
        ``feature``, ``dose_importance``, ``outcome_importance``, ``role``;
        sorted by the smaller of the two importances, largest first.
    """
    from sklearn.inspection import permutation_importance

    from .models import default_model, outcome_model_for
    X = np.asarray(X, float)
    A, Y = np.asarray(A, float), np.asarray(Y, float)
    if binary is None:
        binary = bool(np.all(np.isin(Y, (0.0, 1.0)))) and len(np.unique(Y)) == 2
    names = list(names) if names is not None else [f"x{j}" for j in range(X.shape[1])]
    rng = np.random.default_rng(random_state)
    tr = rng.permutation(len(A)) < len(A) // 2
    te = ~tr
    cat = list(categorical_features or [])
    dm = default_model(cat, n_jobs=n_jobs, random_state=random_state).fit(X[tr], A[tr])
    XA = np.column_stack([X, A])
    om = outcome_model_for(binary, cat, n_jobs=n_jobs, random_state=random_state).fit(XA[tr], Y[tr])
    imp_a = permutation_importance(dm, X[te], A[te], scoring="r2", n_repeats=n_repeats,
                                   random_state=random_state, n_jobs=n_jobs).importances_mean
    imp_y = permutation_importance(om, XA[te], Y[te], scoring="r2", n_repeats=n_repeats,
                                   random_state=random_state, n_jobs=n_jobs).importances_mean[:-1]
    role = np.where((imp_a > threshold) & (imp_y > threshold), "confounder",
                    np.where(imp_a > threshold, "dose only (instrument-like)",
                             np.where(imp_y > threshold, "outcome only", "neither")))
    df = pd.DataFrame({"feature": names, "dose_importance": imp_a, "outcome_importance": imp_y,
                       "role": role})
    key = np.minimum(df.dose_importance, df.outcome_importance)
    return df.reindex(key.sort_values(ascending=False).index).reset_index(drop=True)


def plot_balance(df, threshold=BALANCE_THRESHOLD, ax=None):
    """Balance plot from :func:`balance`: absolute association before and after weighting.

    Parameters
    ----------
    df : DataFrame
        Output of :func:`balance`.
    threshold : float, default 0.1
        Reference line.
    ax : matplotlib Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt
    d = df.iloc[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, max(2.5, 0.28 * len(d) + 1)))
    y = np.arange(len(d))
    ax.hlines(y, d.before.abs(), d.after.abs(), color="#d1d5db", linewidth=1)
    ax.scatter(d.before.abs(), y, color="#9ca3af", label="Before weighting", zorder=3)
    ax.scatter(d.after.abs(), y, color="#2a78d6", label="After weighting", zorder=3)
    ax.axvline(threshold, color="#6b7280", linestyle=(0, (4, 3)), linewidth=1)
    ax.set_yticks(y, d.feature)
    ax.set_xlabel("|Association with the dose|")
    ax.legend(frameon=False, loc="lower right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.figure.tight_layout()
    return ax


def plot_confounder_map(df, threshold=0.01, ax=None, label_top=12):
    """Scatter of dose importance against outcome importance, from :func:`confounder_map`.

    Parameters
    ----------
    df : DataFrame
        Output of :func:`confounder_map`.
    threshold : float, default 0.01
        Reference lines.
    ax : matplotlib Axes, optional
    label_top : int, default 12
        Label this many variables, most important first.

    Returns
    -------
    matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    colors = {"confounder": "#2a78d6", "dose only (instrument-like)": "#eb6834",
              "outcome only": "#1baf7a", "neither": "#9ca3af"}
    x, y = df.dose_importance.clip(lower=0), df.outcome_importance.clip(lower=0)
    for role, c in colors.items():
        m = df.role == role
        if m.any():
            ax.scatter(x[m], y[m], color=c, label=role, zorder=3)
    for i in range(min(label_top, len(df))):
        ax.annotate(df.feature.iloc[i], (x.iloc[i], y.iloc[i]), fontsize=8, xytext=(4, 3),
                    textcoords="offset points", color="#374151")
    ax.axvline(threshold, color="#d1d5db", linewidth=1)
    ax.axhline(threshold, color="#d1d5db", linewidth=1)
    ax.set_xlabel("Importance for the dose (R-squared drop)")
    ax.set_ylabel("Importance for the outcome (R-squared drop)")
    ax.legend(frameon=False, fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.figure.tight_layout()
    return ax


def report(model, verbose=True):
    """Every check in one place, each marked ok, warn or info.

    Parameters
    ----------
    model : HierarchicalDoseResponse
        From :func:`fit_dose_response`.
    verbose : bool, default True
        Print the table.

    Returns
    -------
    pandas.DataFrame
        ``check``, ``status``, ``value``, ``detail``.
    """
    rows = []

    def add(check, status, value, detail=""):
        rows.append((check, status, value, detail))

    diag = model.diagnostics()
    ess = diag["weights"]["ess_share"]
    add("Overlap: effective sample size", "ok" if ess >= ESS_WARN else "warn", f"{ess:.0%} of n",
        "" if ess >= ESS_WARN else "few units carry the weights; consider trimming the dose range")
    ob = overlap_by_dose(model)
    thin = ob[ob.ess_share < ESS_FAIL]
    add("Overlap along the dose", "ok" if thin.empty else "warn",
        f"min {ob.ess_share.min():.0%} per band",
        "" if thin.empty else "thin support at doses " + ", ".join(
            f"{r.lo:.3g}-{r.hi:.3g}" for r in thin.itertuples()))
    bal = balance(model)
    bad = bal[bal.imbalanced]
    worse = bad[bad.after.abs() > bad.before.abs() + 0.05]       # imbalanced, and weighting made it so
    worst = bal.after.abs().max() if len(bal) else 0.0
    status = "ok" if bad.empty else ("warn" if not worse.empty else "info")
    detail = ""
    if not worse.empty:
        detail = "weighting made these more linked to the dose: " + ", ".join(worse.feature.head(5))
    elif not bad.empty:
        detail = ("left for the outcome model to correct (the weights are capped): "
                  + ", ".join(bad.feature.head(5)))
    add("Balance after weighting", status, f"max |assoc.| {worst:.2f}", detail)
    fit = nuisance_fit(model)
    add("Outcome model fit", "info", f"R2 {fit['outcome_r2']:.2f}", "out of fold")
    if fit["dose_r2"] is not None:
        add("Dose model fit", "info" if fit["dose_r2"] < 0.9 else "warn", f"R2 {fit['dose_r2']:.2f}",
            "out of fold" if fit["dose_r2"] < 0.9 else "the confounders leave little variation in the dose")
        ok = fit["pit_ks"] <= fit["pit_ks_limit"]
        add("Dose model calibration", "ok" if ok else "warn", f"KS {fit['pit_ks']:.3f}",
            f"tails {fit['pit_tails'][0]:.1%} / {fit['pit_tails'][1]:.1%} (2.5% each if calibrated)"
            + ("" if ok else "; the density, and so the weights, are off"))
    pen = diag["penalties"]
    lo_edge = pen["grid_edges"][0]          # the upper edge (a straight line, full pooling) is a fine fit
    named = [("smoothness", pen["smooth"])] + [(f"level {i}", v) for i, v in enumerate(pen["levels"])]
    edge = [name for name, v in named if np.isclose(v, lo_edge)]
    add("Smoothing penalties", "ok" if not edge else "warn", f"smooth {pen['smooth']:.3g}",
        "" if not edge else f"{', '.join(edge)} at the lower edge of lam_grid: may be under-smoothed")
    if "first_stage" in diag:
        fs = diag["first_stage"]
        add("IV first stage", "ok" if fs["f_stat"] >= 10 else "warn", f"F {fs['f_stat']:.0f}",
            f"instrument explains {fs['partial_r2']:.0%} of the dose variance X leaves; F > 10 is "
            "a rough guide only, read it with the overlap rows")
    if model.level_keys_:
        sup = model.supports()
        narrow = sup[sup.share_of_range < 0.5]
        add("Group dose ranges", "ok" if narrow.empty else "info",
            f"{len(narrow)} of {len(sup)} groups cover < 50% of the range",
            "" if narrow.empty else "evaluate each group on model.grid(path), not the global range")
    out = pd.DataFrame(rows, columns=["check", "status", "value", "detail"])
    if verbose:
        with pd.option_context("display.max_colwidth", 90, "display.width", 200):
            print(out.to_string(index=False))
    return out


def placebo_outcome(X, A, y_placebo, main=None, a_grid=None, path=None, **fit_kwargs):
    """Fit the curve on an outcome the dose cannot affect; it should be flat.

    Use something fixed before the dose was set: last month's CSAT, spend in
    the previous quarter, tenure at the time. If the dose still "affects" it,
    the adjustment is missing something that also drives the real outcome.
    Works with any design (pass ``z=`` for IV, ``groups=`` and so on through
    ``fit_kwargs``). For difference-in-differences, :func:`placebo_check` does
    the two-pre-period version.

    Judge the placebo by its size relative to the real curve, not only by
    whether its band includes zero.

    Parameters
    ----------
    X, A : array-like
        Confounders and dose, as for the main fit.
    y_placebo : array-like
        The placebo outcome.
    main : HierarchicalDoseResponse, optional
        The real fit, to express the placebo's size relative to it.
    a_grid : array-like, optional
        Doses; default ``grid(path)`` of ``main`` (or of the placebo fit).
    path : tuple, optional
        Group path.
    **fit_kwargs
        Passed to :func:`fit_dose_response`.

    Returns
    -------
    dict
        ``grid``, ``placebo`` (centred curve), ``se``, ``max_abs``,
        ``share_band_excludes_zero``, ``model`` and, with ``main``,
        ``effect_range`` and ``relative`` (``max_abs / effect_range``; small is
        good).
    """
    from . import fit_dose_response
    A = np.asarray(A, float)
    m = fit_dose_response(X, A, y_placebo, **fit_kwargs)
    if a_grid is None:
        a_grid = (main if main is not None else m).grid(path, 40)
    a_grid = np.asarray(a_grid, float)
    est, se = m.curve(a_grid, path, centre=True)
    out = {"grid": a_grid, "placebo": est, "se": se, "max_abs": float(np.nanmax(np.abs(est))),
           "share_band_excludes_zero": float(np.nanmean(np.abs(est) > 1.96 * se)), "model": m}
    if main is not None:
        eff, _ = main.curve(a_grid, path, centre=True)
        rng = float(np.nanmax(eff) - np.nanmin(eff))
        out["effect_range"] = rng
        out["relative"] = out["max_abs"] / rng if rng > 0 else np.inf
    return out


def stability_check(X, A, Y, n_seeds=5, a_grid=None, path=None, **fit_kwargs):
    """Refit with different random seeds (folds, boosting) and see how much the curve moves.

    The bands condition on one split of the data into cross-fitting folds. If
    another split moves the curve by a sizeable share of its standard error,
    the nuisance models are unstable and the bands understate the
    uncertainty: use more folds, simpler models, or average the curves.

    Parameters
    ----------
    X, A, Y : array-like
        As for :func:`fit_dose_response`.
    n_seeds : int, default 5
        Number of refits (seeds 0 to n_seeds - 1).
    a_grid : array-like, optional
        Doses; default ``grid(path)`` of the first fit.
    path : tuple, optional
        Group path.
    **fit_kwargs
        Passed to :func:`fit_dose_response` (not ``random_state``).

    Returns
    -------
    dict
        ``grid``, ``curves`` (n_seeds x grid, centred), ``mean``, ``seed_sd``
        (spread across seeds at each dose), ``se`` (mean pointwise standard
        error) and ``ratio`` (max of seed_sd / se). A ratio of 0.5 adds about
        12% to the standard error if seeds were averaged in; above it, the
        seed is a material source of uncertainty.
    """
    from . import fit_dose_response
    if n_seeds < 2:
        raise ValueError("n_seeds must be at least 2.")
    fit_kwargs.pop("random_state", None)
    curves, ses = [], []
    for s in range(n_seeds):
        m = fit_dose_response(X, A, Y, random_state=s, **fit_kwargs)
        if a_grid is None:
            a_grid = m.grid(path, 40)
        a_grid = np.asarray(a_grid, float)
        e, se = m.curve(a_grid, path, centre=True)
        curves.append(e)
        ses.append(se)
    curves, se = np.array(curves), np.mean(ses, axis=0)
    sd = curves.std(axis=0, ddof=1)
    return {"grid": a_grid, "curves": curves, "mean": curves.mean(axis=0), "seed_sd": sd, "se": se,
            "ratio": float(np.nanmax(sd / np.maximum(se, 1e-12)))}
