"""Sensitivity of a dose-response curve to a confounder you did not measure.

Omitted-variable bias bounds for debiased estimators (Chernozhukov, Cinelli,
Newey, Sharma and Syrgkanis 2022, "Long story short"), applied to each point
(or contrast) of the curve.

Every point of the fitted curve is a weighted sum of the rows' pseudo-outcomes,
so its debiasing weight for row i is ``alpha_i = n * c_i * w_i``: the curve's
own weight on the row (``c``, from the penalised spline fit) times the row's
density-ratio weight ``w = varpi / pi``. If a confounder U was left out, the
bias of that point is bounded by

    |bias| <= rho * S * C_Y * C_D,   S^2 = E[(Y - mu)^2] * E[alpha^2],

where ``C_Y^2 = r2_y`` is the share of the outcome's residual variance (given
X and the dose) that U would explain, and ``C_D^2 = r2_a / (1 - r2_a)`` with
``r2_a`` the share of the dose's residual variance (given X) that U would
explain. ``rho <= 1`` is the correlation between the two pieces of bias; 1 is
the worst case. ``C_D`` uses the partially linear model's link between the
dose's partial R-squared and the debiasing weight, which keeps both
parameters on the familiar partial R-squared scale; it is an approximation for
a nonlinear dose model.

Two more approximations: the weights are the capped ones the curve uses, so
``E[alpha^2]`` is that of the fitted estimator, not of the uncapped
representer; and the bounds are pointwise. Read them as an order of magnitude
("would a confounder half as strong as tenure flatten the curve?"), not as
exact limits.

Set ``r2_y`` and ``r2_a`` with :func:`benchmark`: "a confounder k times as
strong as tenure". Under ``design="did"`` the outcome is the change, so the
bounds are for a confounder of the change. They are not defined for
``design="iv"``, whose whole point is a confounder you could not measure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .nuisance import capped_weights


def _check(model, rho, level=None):
    if getattr(model, "estimator_", "dr") == "plugin":
        raise ValueError('sensitivity bounds use the doubly robust weights, which estimator="plugin" does not; refit with estimator="dr".')
    if getattr(model, "design_", None) == "iv":
        raise ValueError('sensitivity bounds are not defined for design="iv"; check the '
                         "instrument with iv_checks instead.")
    if not 0 < rho <= 1:
        raise ValueError("rho must be in (0, 1].")
    if level is not None and not 0 < level < 1:
        raise ValueError("level must be in (0, 1).")


def _alpha(model, a_grid, path, centre):
    """Debiasing weight of each row for each point of the curve, and E[(Y - mu)^2]."""
    nuis = model.nuisances_
    w, _ = capped_weights(nuis, model._diag_data[2])
    C = model.row_weights(a_grid, path, centre)               # (n, G)
    return len(w) * C * w[:, None], float(np.mean((model._Y - nuis.mu) ** 2))


def _bound(S, r2_y, r2_a, rho):
    if not (0 <= r2_y <= 1 and 0 <= r2_a < 1):
        raise ValueError("r2_y must be in [0, 1] and r2_a in [0, 1).")
    return rho * S * np.sqrt(r2_y) * np.sqrt(r2_a / (1 - r2_a))


def sensitivity(model, a_grid=None, r2_y=0.05, r2_a=0.05, rho=1.0, path=None, centre=True, level=0.95):
    """Bias bounds and bias-aware bands for a curve, given how strong a hidden confounder could be.

    Parameters
    ----------
    model : HierarchicalDoseResponse
        From :func:`fit_dose_response`.
    a_grid : array-like, optional
        Doses; default ``model.grid(path)``.
    r2_y : float, default 0.05
        Share of the outcome's variance left after X and the dose that the
        confounder would explain.
    r2_a : float, default 0.05
        Share of the dose's variance left after X that it would explain.
    rho : float, default 1.0
        Correlation of the two biases; 1 is the worst case.
    path : tuple, optional
        Group path; see :meth:`HierarchicalDoseResponse.curve`.
    centre : bool, default True
        Bounds for the shape (the curve minus its mean), which is what most
        decisions rest on and which a confounder that only shifts the level
        cannot bias.
    level : float, default 0.95
        Level of the bias-aware band.

    Returns
    -------
    dict
        ``grid``, ``est``, ``se``, ``bias_bound`` (approximate largest bias
        at each dose), ``lo`` and ``hi`` (the estimate +- the bias bound,
        widened by the pointwise sampling error), and ``S`` (the bias per
        unit of ``C_Y * C_D``).
    """
    _check(model, rho, level)
    a_grid = model.grid(path) if a_grid is None else np.asarray(a_grid, float)
    est, se = model.curve(a_grid, path, centre)
    alpha, sigma2 = _alpha(model, a_grid, path, centre)
    S = np.sqrt(sigma2 * np.mean(alpha ** 2, axis=0))
    b = _bound(S, r2_y, r2_a, rho)
    z = norm.ppf(0.5 + level / 2)
    return {"grid": a_grid, "est": est, "se": se, "bias_bound": b, "lo": est - b - z * se,
            "hi": est + b + z * se, "S": S, "r2_y": r2_y, "r2_a": r2_a, "rho": rho}


def robustness_value(model, a_from, a_to, path=None, rho=1.0, level=None):
    """How strong a hidden confounder must be to explain away a contrast.

    The contrast is the change in the curve from ``a_from`` to ``a_to``. The
    robustness value is the r such that a confounder with ``r2_y = r2_a = r``
    could bring it to zero (or, with ``level``, bring its confidence interval
    to include zero). Compare it with :func:`benchmark`: if no observed
    variable comes close, a hidden one would have to be unusually strong.

    Parameters
    ----------
    model : HierarchicalDoseResponse
        From :func:`fit_dose_response`.
    a_from, a_to : float
        The two doses.
    path : tuple, optional
        Group path.
    rho : float, default 1.0
        Correlation of the two biases.
    level : float, optional
        E.g. 0.95: explain away the contrast's confidence limit nearest zero,
        not just the estimate.

    Returns
    -------
    dict
        ``contrast``, ``se``, ``S`` and ``rv`` (between 0 and 1).
    """
    _check(model, rho, level)
    est, se = model.contrast(a_from, a_to, path)
    alpha, sigma2 = _alpha(model, [a_from, a_to], path, False)
    S = float(np.sqrt(sigma2 * np.mean((alpha[:, 1] - alpha[:, 0]) ** 2)))   # alpha(to) - alpha(from)
    target = abs(est) if level is None else max(abs(est) - norm.ppf(0.5 + level / 2) * se, 0.0)
    if target == 0:
        return {"contrast": est, "se": se, "S": S, "rv": 0.0}
    if S == 0:
        return {"contrast": est, "se": se, "S": S, "rv": 1.0}
    # solve rho * S * sqrt(r) * sqrt(r / (1 - r)) = target  ->  r / sqrt(1 - r) = target / (rho S)
    k = target / (rho * S)
    r = (-k ** 2 + np.sqrt(k ** 4 + 4 * k ** 2)) / 2       # r^2 = k^2 (1 - r)
    return {"contrast": est, "se": se, "S": S, "rv": float(min(r, 1.0))}


def benchmark(model, features, k=1.0, n_jobs=None, random_state=0):
    """Partial R-squared of observed confounders, to calibrate ``r2_y`` and ``r2_a``.

    For each feature, refits the outcome model without it (on X and the dose)
    and the dose model without it (on X), and measures how much of the
    remaining variance the feature explained, out of sample. Scaling both by
    ``k`` ("a confounder k times as strong as tenure", capped below 1) is a
    heuristic: Chernozhukov et al. give exact benchmark bounds that are not
    linear in k.

    Parameters
    ----------
    model : HierarchicalDoseResponse
        From :func:`fit_dose_response`.
    features : list of str
        Feature names, as in ``model.balance()``.
    k : float, default 1.0
        Multiplier.
    n_jobs : int, optional
        Parallel jobs.
    random_state : int, default 0
        Seed.

    Returns
    -------
    pandas.DataFrame
        ``feature``, ``r2_y``, ``r2_a`` (each times ``k``).
    """
    from .models import default_model, outcome_model_for
    _check(model, 1.0)
    X, A, Y = model._X_diag, model._diag_data[0], model._Y
    names, cat = list(model._feature_names), list(model._model_cat or [])   # as the fit's models
    rng = np.random.default_rng(random_state)
    tr = rng.permutation(len(A)) < len(A) // 2
    te = ~tr

    binary_y = getattr(model, "outcome_", "continuous") == "binary"

    def mse(Xf, y, cat_f, binary=False):
        f = outcome_model_for(binary, cat_f or None, n_jobs=n_jobs, random_state=random_state) if binary \
            else default_model(cat_f or None, n_jobs=n_jobs, random_state=random_state)
        m = f.fit(Xf[tr], y[tr])
        return float(np.mean((y[te] - m.predict(Xf[te])) ** 2))

    XA = np.column_stack([X, A])
    full_y, full_a = mse(XA, Y, cat, binary_y), mse(X, A, cat)
    rows = []
    for f in features:
        if f not in names:
            raise ValueError(f"unknown feature {f!r}; see model.balance() for names.")
        j = names.index(f)
        keep = [c for c in range(X.shape[1]) if c != j]
        cat_f = [keep.index(c) for c in cat if c != j]
        ry = max(0.0, 1 - full_y / mse(XA[:, keep + [X.shape[1]]], Y, cat_f, binary_y))
        ra = max(0.0, 1 - full_a / mse(X[:, keep], A, cat_f))
        rows.append((f, min(k * ry, 0.999), min(k * ra, 0.999)))
    return pd.DataFrame(rows, columns=["feature", "r2_y", "r2_a"])


def plot_sensitivity(res, ax=None, label=None):
    """Curve with its bias-aware band from :func:`sensitivity`.

    Parameters
    ----------
    res : dict
        Output of :func:`sensitivity`.
    ax : matplotlib Axes, optional
    label : str, optional
        Legend label for the band.

    Returns
    -------
    matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.2))
    g = res["grid"]
    z = (res["hi"] - res["est"] - res["bias_bound"]) / np.maximum(res["se"], 1e-12)
    ax.fill_between(g, res["lo"], res["hi"], color="#eb6834", alpha=0.15, linewidth=0,
                    label=label or f"Bias-aware band (r2_y={res['r2_y']:g}, r2_a={res['r2_a']:g})")
    ax.fill_between(g, res["est"] - z * res["se"], res["est"] + z * res["se"], color="#2a78d6",
                    alpha=0.2, linewidth=0, label="No hidden confounding")
    ax.plot(g, res["est"], color="#2a78d6", linewidth=2)
    ax.axhline(0, color="#9ca3af", linewidth=0.8)
    ax.set_xlabel("Dose")
    ax.set_ylabel("Outcome (centred)")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax
