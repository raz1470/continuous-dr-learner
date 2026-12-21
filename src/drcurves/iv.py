"""Instrumental variables for a continuous dose: the control-function design.

With an unmeasured confounder U, the dose A and the outcome Y share a cause we
cannot adjust for. An instrument Z moves the dose but has no other path to the
outcome. If the dose is set by a first stage

    A = h(X, Z, eta),   h strictly increasing in a single unobservable eta,

then V = F(A | X, Z), the rank of a unit's dose among units with the same X
and Z, recovers eta, and conditioning on (X, V) removes the confounding
(Imbens and Newey 2009). The dose-response curve is then the outcome model
averaged over (X, V), which is exactly what the doubly robust pipeline
estimates once V is added to the confounders.

The first stage here is the location-scale :class:`GPS`,
``A = m(X, Z) + s(X, Z) * e``. Under it the standardised residual ``e`` is a
one-to-one function of V, so ``e`` is used as the control variable.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone

from .models import default_model
from .nuisance import GPS, _folds


def control_function(X, Z, A, first_stage=None, n_folds=5, fold_groups=None,
                     categorical_features=None, n_jobs=None, random_state=0):
    """Cross-fitted control variable and first-stage strength.

    Parameters
    ----------
    X : ndarray
        Numeric confounders (as built by ``prepare_X``).
    Z : array-like
        Instrument(s), one row per observation.
    A : array-like
        The dose.
    first_stage : GPS, optional
        Location-scale model for A given (X, Z). Default :class:`GPS`.
    n_folds : int, default 5
        Cross-fitting folds.
    fold_groups : array-like, optional
        Ids kept together in cross-fitting.
    categorical_features : list of int, optional
        Columns of X treated as categorical by the default models.
    n_jobs : int, optional
        Parallel jobs for the default models.
    random_state : int, default 0
        Seed.

    Returns
    -------
    V : ndarray
        Out-of-fold standardised first-stage residual, one per row.
    strength : dict
        ``r2_x`` and ``r2_xz``: out-of-fold R-squared of the dose from X alone
        and from X and Z; ``partial_r2``: the share of the dose variance left
        by X that Z explains; ``f_stat``: the matching F statistic,
        ``partial_r2 / k`` over ``(1 - partial_r2) / (n - k - 1)``, a rough
        guide (the first stage is not linear) where below about 10 signals a
        weak instrument.
    """
    A = np.asarray(A, float)
    Z = np.asarray(Z, float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    if len(Z) != len(A) or not np.all(np.isfinite(Z)):
        raise ValueError("z must be finite, with one row per observation.")
    if np.all(np.ptp(Z, axis=0) == 0):
        raise ValueError("z is constant: an instrument has to vary.")
    X = np.asarray(X, float)
    XZ = np.column_stack([X, Z])
    if first_stage is None:
        first_stage = GPS(categorical_features=categorical_features, n_jobs=n_jobs,
                          random_state=random_state)
    elif not isinstance(first_stage, GPS):
        raise TypeError("first_stage must be a GPS (a location-scale model of the dose); "
                        "pass your regressors as GPS(mean_model=..., scale_model=...).")
    x_only = default_model(categorical_features, n_jobs=n_jobs, random_state=random_state)
    fold = _folds(len(A), n_folds, fold_groups, random_state)
    V, pred_xz, pred_x = np.empty(len(A)), np.empty(len(A)), np.empty(len(A))
    for k in range(n_folds):
        tr, te = fold != k, fold == k
        g = clone(first_stage).fit(XZ[tr], A[tr])
        pred_xz[te] = g.mean_model_.predict(XZ[te])
        V[te] = (A[te] - pred_xz[te]) / g._scale(XZ[te])
        pred_x[te] = (clone(x_only).fit(X[tr], A[tr]).predict(X[te]) if X.shape[1]
                      else A[tr].mean())
    sst = np.sum((A - A.mean()) ** 2)
    sse_x, sse_xz = np.sum((A - pred_x) ** 2), np.sum((A - pred_xz) ** 2)
    partial = max(0.0, 1 - sse_xz / sse_x)
    n, k = len(A), Z.shape[1]
    f_stat = (partial / k) / max((1 - partial) / (n - k - 1), 1e-300)
    strength = {"r2_x": float(1 - sse_x / sst), "r2_xz": float(1 - sse_xz / sst),
                "partial_r2": float(partial), "f_stat": float(f_stat), "n_instruments": int(k)}
    return V, strength


def _partial_test(X, Z, w, model, fold):
    """Partial out X from w and from each instrument (out of fold), then an OLS F-test of the
    residualised w on the residualised instruments (as in the partialling-out step of DML)."""
    def resid(y):
        r = np.empty(len(y))
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            r[te] = y[te] - (clone(model).fit(X[tr], y[tr]).predict(X[te]) if X.shape[1]
                             else y[tr].mean())
        return r
    rw = resid(np.asarray(w, float))
    RZ = np.column_stack([resid(Z[:, j]) for j in range(Z.shape[1])])
    coef, *_ = np.linalg.lstsq(RZ, rw, rcond=None)
    sse = np.sum((rw - RZ @ coef) ** 2)
    n, k = len(rw), RZ.shape[1]
    r2 = max(0.0, 1 - sse / np.sum(rw ** 2))
    f = (r2 / k) / max((1 - r2) / (n - k), 1e-300)
    from scipy.stats import f as fdist
    return {"partial_r2": float(r2), "f_stat": float(f), "p_value": float(fdist.sf(f, k, n - k)),
            "coef": coef.tolist()}


def iv_checks(X, z, A, Y=None, placebos=None, subset=None, n_folds=5, fold_groups=None,
              n_jobs=None, random_state=0):
    """Checks for an instrument: relevance, plus falsification tests of the untestable parts.

    Each test partials X out of both sides with cross-fitted models and asks
    how much of what is left the instrument explains.

    Parameters
    ----------
    X : array-like or DataFrame
        Confounders, as passed to :func:`fit_dose_response`.
    z : array-like
        Instrument(s).
    A : array-like
        The dose.
    Y : array-like, optional
        The outcome; needed for the ``subset`` check.
    placebos : dict of array-like, optional
        Variables fixed before the instrument could act (e.g. last month's
        outcome, tenure), not in X. A valid instrument should not predict
        them: a small p-value here is evidence against independence.
    subset : array-like of bool, optional
        Rows where you expect the instrument *not* to move the dose (e.g.
        priority queues that staffing does not affect). There, the reduced
        form (outcome on instrument) should also be about zero; if the
        instrument still moves the outcome, it has a path that bypasses the
        dose, and exclusion fails.
    n_folds, fold_groups, n_jobs, random_state
        As in :func:`fit_dose_response`.

    Returns
    -------
    dict
        ``first_stage`` (relevance: should be strong); ``placebos``
        (``{name: test}``, should be null); and with ``subset``,
        ``subset_first_stage`` (should be null, confirming the premise) and
        ``subset_reduced_form`` (should be null). Each test has
        ``partial_r2``, ``f_stat``, ``p_value`` and ``coef``.

    Notes
    -----
    Passing these checks does not prove an instrument valid; exclusion can
    fail in ways no data can reveal. Failing one is strong evidence against it.
    """
    from . import prepare_X
    Xn = prepare_X(X)
    A = np.asarray(A, float)
    Z = np.asarray(z, float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    model = default_model(n_jobs=n_jobs, random_state=random_state)
    fold = _folds(len(A), n_folds, fold_groups, random_state)
    n = len(A)
    if len(Z) != n or len(Xn) != n:
        raise ValueError("X, z and A must have one row per observation.")
    out = {"first_stage": _partial_test(Xn, Z, A, model, fold), "placebos": {}}
    for name, w in (placebos or {}).items():
        if len(w) != n:
            raise ValueError(f"placebo {name!r} must have one value per observation.")
        out["placebos"][name] = _partial_test(Xn, Z, np.asarray(w, float), model, fold)
    if subset is not None:
        s = np.asarray(subset, bool)
        if len(s) != n or s.sum() < 2 * n_folds:
            raise ValueError(f"subset must be one boolean per observation, with at least {2 * n_folds} True.")
        if Y is None:
            raise ValueError("subset needs Y (the outcome) for the reduced-form check.")
        fs = _folds(int(s.sum()), n_folds, None if fold_groups is None else np.asarray(fold_groups)[s],
                    random_state)
        out["subset_first_stage"] = _partial_test(Xn[s], Z[s], A[s], model, fs)
        out["subset_reduced_form"] = _partial_test(Xn[s], Z[s], np.asarray(Y, float)[s], model, fs)
    return out
