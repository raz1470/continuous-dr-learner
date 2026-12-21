"""Bootstrap for the full pipeline (nuisances -> pseudo-outcomes -> pooled splines).

The analytic bands from HierarchicalDoseResponse treat the nuisance models and
the tuned penalties as fixed. The bootstrap refits everything, so it also
captures their variability. It is slow (every replicate refits the boosted
models), so use it to check the analytic bands once, not routinely.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .nuisance import GPS, cross_fit_nuisances, pseudo_outcomes
from .pooled import HierarchicalDoseResponse


def _resample(n, groups, stratify, rng, half=False):
    """Row indices for one replicate: n draws with replacement, or (``half``) half the rows
    without replacement; within each leaf group when ``groups`` is given."""
    if groups is None or not stratify:
        return np.sort(rng.choice(n, n // 2, replace=False)) if half else rng.integers(0, n, n)
    leaf = groups.astype(str).agg("\x1f".join, axis=1).to_numpy()
    idx = []
    for g in pd.unique(leaf):
        rows = np.flatnonzero(leaf == g)
        if half:
            idx.append(np.sort(rng.choice(rows, max(1, len(rows) // 2), replace=False)))
        else:
            idx.append(rng.choice(rows, len(rows), replace=True))
    return np.concatenate(idx)


def bootstrap_curves(X, A, Y, outcome_model, gps, a_grid, paths=(None,), groups=None,
                     pooling="partial", n_boot=100, refit_nuisances=True, retune=True,
                     n_folds=5, n_basis=10, level=0.95, centre=False, z=None, scheme=None,
                     random_state=0, verbose=False, estimator="dr"):
    """Bootstrap bands for one or more curves.

    Rows are resampled within each leaf group, so every group appears in every
    replicate and its curve stays defined. The band is pointwise; use the
    stored draws for any other summary.

    Two schemes. ``"resample"`` draws n rows with replacement and gives
    percentile bands. ``"half"`` (half-sampling) draws half the rows without
    replacement, so no row appears twice, and centres the band on the
    full-sample curve: est + quantiles of (draw - mean draw). Duplicated rows
    land on both sides of the nuisance models' internal splits (the stacking
    blend, the dose model's residual split, boosting's early-stopping split),
    which makes residuals look too small and the weights explode; half-sampling
    avoids that, and each replicate is also about twice as fast. For a
    root-n estimate the spread of half-sample curves about their mean matches
    the full-sample spread. In practice half-samples have heavier-tailed
    weights, so the bands tend to be wide rather than narrow. With groups,
    half of each leaf group is drawn; a group of one row is in every
    replicate, so the bands of very small groups miss their own sampling
    noise.

    Parameters
    ----------
    X : array-like
        Confounders, already numeric (see ``drcurves.prepare_X``).
    A, Y : array-like
        Dose and outcome.
    outcome_model : sklearn regressor or None
        None uses :func:`default_model`.
    gps : GPS, DiscreteGPS or None
        None uses :class:`GPS`.
    a_grid : array-like
        Doses at which to evaluate the curves.
    paths : sequence of tuples, default (None,)
        Group paths to return, e.g. ``[None, ("north",), ("north", "s17")]``.
    groups : DataFrame, optional
        Hierarchy, top to bottom.
    pooling : {"partial", "none", "complete"}, default "partial"
        See :class:`HierarchicalDoseResponse`.
    n_boot : int, default 100
        Bootstrap replicates.
    refit_nuisances : bool, default True
        Refit the outcome model and GPS in every replicate (slow, complete), or
        keep the original pseudo-outcomes (fast, misses nuisance noise).
    retune : bool, default True
        Re-select the penalties by GCV in every replicate.
    n_folds : int, default 5
        Cross-fitting folds.
    n_basis : int, default 10
        B-spline basis functions.
    level : float, default 0.95
        Band level.
    centre : bool, default False
        Bands for the shapes.
    z : array-like, optional
        Instrument(s) for the control-function design (``design="iv"`` in
        :func:`fit_dose_response`). The first stage is refitted in every
        replicate, so the bands include its noise, which the analytic bands
        do not. Needs ``refit_nuisances=True``.
    estimator : {"dr", "plugin"}, default "dr"
        The doubly robust curve, or the S-learner (see
        :func:`fit_dose_response`); for the S-learner this is the only
        source of bands.
    scheme : {"resample", "half"}, optional
        Resampling scheme (see above). Default "half" when the nuisances are
        refitted, else "resample" (which is then safe: no model sees the
        duplicates).
    random_state : int, default 0
        Seed.
    verbose : bool, default False
        Print progress.

    Returns
    -------
    dict
        ``{path: {"est", "lo", "hi", "draws"}}``.
    """
    X, A, Y = np.asarray(X, float), np.asarray(A, float), np.asarray(Y, float)
    a_grid = np.asarray(a_grid, float)
    scheme = scheme or ("half" if refit_nuisances else "resample")
    if scheme not in ("resample", "half"):
        raise ValueError('scheme must be "resample" or "half".')
    half = scheme == "half"
    if z is not None:
        if not refit_nuisances:
            raise ValueError("z needs refit_nuisances=True: the first stage is part of the nuisances.")
        from .iv import control_function
        z = np.asarray(z, float)

        def with_v(idx, fold_groups, seed):
            v, _ = control_function(X[idx], z[idx], A[idx], n_folds=n_folds,
                                    fold_groups=fold_groups, random_state=seed)
            return np.column_stack([X[idx], v])
    rng = np.random.default_rng(random_state)
    if groups is not None:
        groups = pd.DataFrame(groups).reset_index(drop=True)
    leaf = None if groups is None else groups.astype(str).agg("\x1f".join, axis=1).to_numpy()
    if outcome_model is None:
        from .models import default_model
        outcome_model = default_model(random_state=random_state)
    if gps is None:
        gps = GPS(random_state=random_state)

    X0 = with_v(np.arange(len(Y)), None, random_state) if z is not None else X
    nuis = cross_fit_nuisances(X0, A, Y, outcome_model, gps, groups=leaf, n_folds=n_folds,
                               random_state=random_state)
    kind = {"dr": "dr", "plugin": "plugin"}[estimator]
    xi = pseudo_outcomes(nuis, Y, kind)
    base = HierarchicalDoseResponse(n_basis=n_basis, pooling=pooling).fit(A, xi, groups)
    pen = (base.lam_smooth_, base.lam_levels_)
    est = {p: base.curve(a_grid, p, centre)[0] for p in paths}

    draws = {p: [] for p in paths}
    for b in range(n_boot):
        idx = _resample(len(Y), groups, True, rng, half=half)
        g_b = None if groups is None else groups.iloc[idx].reset_index(drop=True)
        if refit_nuisances:
            leaf_b = None if leaf is None else leaf[idx]
            # duplicates of one original row stay in the same fold (no leakage)
            fg = None if half else idx
            Xb = with_v(idx, fg, random_state + b + 1) if z is not None else X[idx]
            nb = cross_fit_nuisances(Xb, A[idx], Y[idx], outcome_model, gps, groups=leaf_b,
                                     n_folds=n_folds, fold_groups=fg,
                                     random_state=random_state + b + 1)
            xi_b = pseudo_outcomes(nb, Y[idx], kind)
        else:
            xi_b = xi[idx]
        m = HierarchicalDoseResponse(n_basis=n_basis, pooling=pooling).fit(
            A[idx], xi_b, g_b, penalties=None if retune else pen)
        for p in paths:
            draws[p].append(m.curve(a_grid, p, centre)[0])
        if verbose:
            print(f"bootstrap {b + 1}/{n_boot}", flush=True)

    out = {}
    q = [(1 - level) / 2, (1 + level) / 2]
    for p in paths:
        d = np.array(draws[p])
        if half:
            lo, hi = est[p] + np.quantile(d - d.mean(axis=0), q, axis=0)
        else:
            lo, hi = np.quantile(d, q, axis=0)
        out[p] = {"est": est[p], "lo": lo, "hi": hi, "draws": d}
    return out
