"""Doubly robust, nonlinear, hierarchically pooled dose-response curves."""
import warnings

import numpy as np
import pandas as pd

from .models import ProbabilityRegressor, default_classifier, default_model, outcome_model_for
from .nuisance import GPS, DiscreteGPS, Nuisances, capped_weights, cross_fit_nuisances, pseudo_outcomes
from .pooled import HierarchicalDoseResponse
from .bootstrap import bootstrap_curves
from .balance import BalancingWeights
from .check import coverage_check
from .did import placebo_check
from .iv import iv_checks
from .diagnose import (balance, confounder_map, nuisance_fit, overlap_by_dose, placebo_outcome, plot_balance,
                       plot_confounder_map, report, stability_check)
from .groups import compare_fits, group_curves, plot_group_curves
from .sensitivity import benchmark, plot_sensitivity, robustness_value, sensitivity

__version__ = "0.2.0"

# Supported public API. Everything else (drcurves.riesz, drcurves.simulate, prepare_X) is
# experimental or internal and may change without notice before 1.0.
__all__ = [
    # one call
    "fit_dose_response", "HierarchicalDoseResponse",
    # models and weights
    "default_model", "GPS", "DiscreteGPS", "BalancingWeights",
    # checks
    "coverage_check", "bootstrap_curves", "placebo_check", "iv_checks", "balance", "overlap_by_dose",
    "nuisance_fit", "confounder_map", "placebo_outcome", "stability_check", "report", "sensitivity",
    "robustness_value", "benchmark", "ProbabilityRegressor", "default_classifier", "group_curves",
    "plot_group_curves", "compare_fits", "plot_balance", "plot_confounder_map", "plot_sensitivity",
    # building blocks for custom pipelines
    "cross_fit_nuisances", "pseudo_outcomes", "Nuisances",
]


def prepare_X(X, groups=None, add_group_codes=True):
    """Numeric feature matrix for the nuisance models.

    DataFrame columns of dtype object/category/bool are integer-coded. With
    add_group_codes, one integer code per hierarchy level is appended so the
    nuisance models can learn group effects (tree models split on codes fine;
    pass categorical_features to HistGradientBoosting for native handling,
    which is limited to 255 levels).
    """
    if isinstance(X, pd.DataFrame):
        cols = []
        for c in X.columns:
            col = X[c]
            if not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
                cols.append(pd.factorize(col)[0].astype(float))
            else:
                cols.append(col.to_numpy(float))
        Xn = np.column_stack(cols) if cols else np.empty((len(X), 0))
    else:
        Xn = np.asarray(X, float)
        if Xn.ndim == 1:
            Xn = Xn[:, None]
    if groups is not None and add_group_codes:
        g = groups.to_frame() if isinstance(groups, pd.Series) else pd.DataFrame(groups)
        codes = [pd.factorize(g.iloc[:, : l + 1].astype(str).agg("|".join, axis=1))[0]
                 for l in range(g.shape[1])]
        Xn = np.column_stack([np.column_stack(codes).astype(float), Xn])
    if np.isinf(Xn).any():
        raise ValueError("X contains inf.")
    return Xn


def _feature_names(X, groups, add_group_codes):
    """Column names of prepare_X's output, and the indices of coded (categorical) DataFrame columns."""
    if isinstance(X, pd.DataFrame):
        names = [str(c) for c in X.columns]
        cat = [j for j, c in enumerate(X.columns)
               if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
    else:
        k = 1 if np.ndim(X) == 1 else np.shape(X)[1]
        names, cat = [f"x{j}" for j in range(k)], []
    if groups is not None and add_group_codes:
        g = groups.to_frame() if isinstance(groups, pd.Series) else pd.DataFrame(groups)
        names = [f"_group:{c}" for c in g.columns] + names
        cat = list(range(g.shape[1])) + [j + g.shape[1] for j in cat]
    return names, cat


def _check_dose(A, max_levels):
    A = np.asarray(A, float)
    if not np.all(np.isfinite(A)):
        raise ValueError("A (the dose) must be finite.")
    vals, counts = np.unique(A, return_counts=True)
    discrete = len(vals) <= max_levels
    top = counts.max() / len(A)
    if not discrete and top > 0.05:
        v = vals[np.argmax(counts)]
        warnings.warn(f"{top:.0%} of doses equal {v:g}: a point mass the continuous GPS cannot "
                      "represent (e.g. zero spend). Weights near that value are unreliable; "
                      "consider modelling 'any dose' separately or analysing A > 0 only.",
                      stacklevel=3)
    return discrete


def _code_columns(Xn, groups, add_group_codes):
    """Indices of the group-code columns prepare_X puts first (treated as categorical)."""
    n_codes = groups.shape[1] if (groups is not None and add_group_codes) else 0
    return list(range(n_codes)) or None


def fit_dose_response(X, A, Y, outcome_model=None, gps=None, groups=None, pooling="partial",
                      n_folds=5, n_basis=10, cluster=None, fold_groups=None,
                      cov_type="bayes", max_weight_quantile=0.99, add_group_codes=True,
                      max_levels=30, y_pre=None, design=None, nuisance_var=True, n_jobs=None,
                      random_state=0, z=None, first_stage=None, outside_support="warn", monotone=None,
                      outcome="auto", estimator="dr"):
    """Fit doubly robust dose-response curves in one call.

    Cross-fits the outcome model and the dose model, builds the doubly robust
    pseudo-outcomes of Kennedy et al. (2017) and smooths them against the dose
    with penalised splines, pooled across ``groups`` if given.

    Parameters
    ----------
    X : array-like or DataFrame
        Confounders. Non-numeric DataFrame columns are coded; missing values
        are allowed.
    A : array-like
        The dose (treatment), one value per row.
    Y : array-like
        The outcome.
    outcome_model : sklearn regressor, optional
        Model for E[Y | X, A]. None uses :func:`default_model`, a spline-ridge
        and boosting stack.
    gps : GPS, DiscreteGPS or BalancingWeights, optional
        The weight model. None picks :class:`DiscreteGPS` when A has at most
        ``max_levels`` distinct values, otherwise :class:`GPS` (density-based
        weights, Kennedy et al. 2017). :class:`BalancingWeights` is an
        alternative for a population curve (``groups=None``).
    groups : DataFrame, optional
        None for one population curve; a DataFrame with one column for flat
        groups, each shrunk toward the global curve; or several columns, top to
        bottom (e.g. ``df[["region", "store"]]``). Levels must be nested.
    pooling : {"partial", "none", "complete"}, default "partial"
        See :class:`HierarchicalDoseResponse`.
    n_folds : int, default 5
        Cross-fitting folds.
    n_basis : int, default 10
        Number of B-spline basis functions for the curve.
    cluster : array-like, optional
        Cluster ids for the robust covariance types.
    fold_groups : array-like, optional
        Ids kept together in cross-fitting (e.g. customer id).
    cov_type : {"bayes", "robust_bayes", "sandwich"}, default "bayes"
        Default covariance for intervals.
    max_weight_quantile : float, default 0.99
        Weights are capped at this quantile, trading a little bias for a lot
        of variance.
    add_group_codes : bool, default True
        Add the group labels to X so the nuisance models can use them.
    max_levels : int, default 30
        A dose with at most this many distinct values is treated as discrete.
    y_pre : array-like, optional
        The outcome before the dose, in the same units. With it, choose
        ``design``.
    design : {"did", "lagged", "iv"}, optional
        ``"did"`` or ``"lagged"`` with ``y_pre`` (default "did"); ``"iv"``
        with ``z`` (the default when ``z`` is given).

        - ``"did"``: fit on the change ``Y - y_pre``. Removes stable unobserved
          traits, but comparing doses needs strong parallel trends: units on
          different doses would have followed the same path had their doses
          been equal.
        - ``"lagged"``: keep Y and adjust for ``y_pre`` as a confounder. Right
          when the dose responds to past outcomes rather than to a stable trait.

        The two bracket the truth when you don't know which applies; check
        ``"did"`` with :func:`placebo_check` on two pre-periods.

        - ``"iv"``: control function (Imbens and Newey 2009) for a confounder
          you could not measure. A cross-fitted first stage of A on (X, z)
          gives each row a control variable V, its dose's rank among rows
          with the same X and z, which is added to the confounders. Needs z
          to move the dose (relevance; see ``diagnostics()["first_stage"]``),
          to affect Y only through the dose (exclusion, not testable), and a
          first stage in which the dose rises with a single unobservable.
          The curve is identified only where z spreads the dose for rows
          with the same X and V, so expect wider bands than without IV.
    z : array-like, optional
        Instrument(s): one column per instrument, one row per observation.
        Implies ``design="iv"``. Not added to the confounders.
    first_stage : GPS, optional
        Location-scale model for the dose given (X, z), used with
        ``design="iv"``. Default :class:`GPS`.
    outside_support : {"warn", "mask", "ignore"}, default "warn"
        What a group's curve does at doses that group never observed; see
        :class:`HierarchicalDoseResponse`. Evaluate a group on
        ``model.grid(path)``, its own dose range, rather than the global one.
    monotone : {None, "increasing", "decreasing"}, optional
        Make every curve and band monotone by rearrangement; see
        :class:`HierarchicalDoseResponse` and ``model.shape_test``.
    estimator : {"dr", "plugin"}, default "dr"
        ``"dr"``: the doubly robust curve. ``"plugin"``: the S-learner (g-
        computation): the outcome model's prediction at each dose, averaged
        over each group's rows, with the same pooling, ranges, shapes and
        designs but no correction for the outcome model's errors. Its error
        is the outcome model's: regularisation shrinks a small dose effect
        toward zero, and where the dose is confounded that bias stays in the
        curve. It has no analytic bands (they would only measure how well a
        spline fits an already smooth curve): curves come with NaN standard
        errors; use ``bootstrap_curves(..., estimator="plugin")``.
    outcome : {"auto", "continuous", "binary"}, default "auto"
        A binary (0/1) outcome's curve is the probability P(Y(a) = 1). For
        it, the default outcome model is a classifier
        (:class:`ProbabilityRegressor`) and curves, draws and bands are kept
        inside [0, 1]. "auto" treats Y as binary when it takes exactly the
        values 0 and 1 (after any ``design="did"`` differencing, which makes
        it continuous). Counts and scores (CSAT 1-5) are continuous: their
        curve is the mean.
    nuisance_var : bool, default True
        Add the variance from estimating m(a), the outcome model averaged over
        X (Kennedy et al. 2017), to the "bayes" and "robust_bayes" bands. Costs
        one extra prediction per row and dose-grid point.
    n_jobs : int, optional
        Parallel jobs for the default models (None = 1, -1 = all cores).
    random_state : int, default 0
        Seed for the folds and the default models.

    Returns
    -------
    HierarchicalDoseResponse
        The fitted curves, with ``.nuisances_``, ``.pseudo_outcomes_`` and
        ``.diagnostics()`` (overlap and fit checks worth reading first).

    See Also
    --------
    placebo_check : Checks the parallel-trends assumption behind ``design="did"``.
    iv_checks : Falsification checks for an instrument.
    coverage_check : Checks the bands on data shaped like yours.

    Examples
    --------
    >>> import numpy as np
    >>> from drcurves import fit_dose_response
    >>> from drcurves.simulate import sim_nonlinear
    >>> X, A, Y, truth = sim_nonlinear(n=3000, seed=1)
    >>> model = fit_dose_response(X, A, Y)
    >>> grid = np.linspace(*np.quantile(A, [0.05, 0.95]), 50)
    >>> est, lo, hi, _ = model.band(grid)
    """
    Y = np.asarray(Y, float)
    A = np.asarray(A, float)
    if z is not None:
        design = design or "iv"
        if design != "iv":
            raise ValueError('z (an instrument) goes with design="iv".')
        if y_pre is not None:
            raise ValueError('design="iv" cannot be combined with y_pre yet.')
    elif design == "iv":
        raise ValueError('design="iv" needs z (the instrument).')
    if design not in (None, "iv") and y_pre is None:
        raise ValueError("design needs y_pre (the outcome before the dose).")
    if y_pre is not None:
        y_pre = np.asarray(y_pre, float)
        design = design or "did"
        if design not in ("did", "lagged"):
            raise ValueError('design must be "did" or "lagged".')
        if y_pre.shape != Y.shape or not np.all(np.isfinite(y_pre)):
            raise ValueError("y_pre must be finite and the same length as Y.")
        if design == "did":
            Y = Y - y_pre
        else:
            X = pd.concat([X.reset_index(drop=True), pd.Series(y_pre, name="_y_pre")], axis=1) \
                if isinstance(X, pd.DataFrame) else np.column_stack([np.asarray(X, float), y_pre])
    _check_inputs(X, A, Y, groups)
    if estimator not in ("dr", "plugin"):
        raise ValueError('estimator must be "dr" or "plugin".')
    if outcome not in ("auto", "continuous", "binary"):
        raise ValueError('outcome must be "auto", "continuous" or "binary".')
    is01 = bool(np.all(np.isin(Y, (0.0, 1.0)))) and len(np.unique(Y)) == 2
    if outcome == "binary" and not is01:
        raise ValueError('outcome="binary" needs Y to take the values 0 and 1.')
    binary = is01 if outcome == "auto" else outcome == "binary"
    if groups is not None:
        groups = groups.to_frame() if isinstance(groups, pd.Series) else pd.DataFrame(groups)
        groups = groups.reset_index(drop=True)
    discrete = _check_dose(A, max_levels)
    names, cat_x = _feature_names(X, groups, add_group_codes)
    Xn = prepare_X(X, groups, add_group_codes)
    cat = _code_columns(Xn, groups, add_group_codes)
    strength = None
    if design == "iv" and discrete:
        raise ValueError(f'design="iv" needs a continuous dose; A has {len(np.unique(A))} distinct '
                         "values. The control function ranks each dose within its (X, z) cell, which "
                         "a dose with few levels cannot do.")
    if design == "iv":
        from .iv import control_function
        V, strength = control_function(Xn, z, A, first_stage=first_stage, n_folds=n_folds,
                                       fold_groups=fold_groups, categorical_features=cat,
                                       n_jobs=n_jobs, random_state=random_state)
        if strength["f_stat"] < 10:
            warnings.warn(f"Weak instrument: z explains {strength['partial_r2']:.1%} of the dose "
                          f"variance left by X (F ~ {strength['f_stat']:.1f}). The IV curve will be "
                          "noisy and pulled toward the confounded one.", stacklevel=2)
        Xn = np.column_stack([Xn, V])          # appended last, so the code columns keep their indices
        names = names + ["_iv_control"]
    if outcome_model is None:
        # the outcome model sees [X, A]; A is appended last, so the code columns keep their indices
        outcome_model = outcome_model_for(binary, cat, n_jobs=n_jobs, random_state=random_state)
    if gps is None:
        gps = (DiscreteGPS(random_state=random_state) if discrete
               else GPS(categorical_features=cat, n_jobs=n_jobs, random_state=random_state))
    elif discrete and type(gps) is GPS:
        warnings.warn(f"A has only {len(np.unique(A))} distinct values; a continuous GPS is not "
                      "a valid density for it. Use DiscreteGPS (the default when gps=None).",
                      stacklevel=2)
    leaf = None if groups is None else groups.astype(str).agg("\x1f".join, axis=1).to_numpy()
    nuis = cross_fit_nuisances(Xn, A, Y, outcome_model, gps, groups=leaf, n_folds=n_folds,
                               max_levels=max_levels, fold_groups=fold_groups,
                               n_jobs=n_jobs, nuisance_var=nuisance_var, random_state=random_state)
    xi = pseudo_outcomes(nuis, Y, kind="dr" if estimator == "dr" else "plugin",
                         max_weight_quantile=max_weight_quantile)
    model = HierarchicalDoseResponse(n_basis=n_basis, pooling=pooling, cov_type=cov_type,
                                     outside_support=outside_support, monotone=monotone,
                                     bounds=(0.0, 1.0) if binary else None).fit(
        A, xi, groups, cluster=cluster,
        nuisance_term=(nuis.a_grid, nuis.q) if estimator == "dr" else None)
    model.estimator_ = estimator
    model.nuisances_ = nuis
    model.pseudo_outcomes_ = xi
    # what the diagnostics need (see HierarchicalDoseResponse.report and friends)
    model._diag_data = (A, leaf, max_weight_quantile)
    model._X_diag, model._Y = Xn, Y
    model._feature_names = names
    model._cat_cols = sorted(set(cat or []) | set(cat_x))    # categorical for balance
    model._model_cat = cat                                    # categorical for the nuisance models
    model._fit_opts = {"n_jobs": n_jobs, "random_state": random_state}
    model.design_ = design or "levels"
    model.outcome_ = "binary" if binary else "continuous"
    model.first_stage_ = strength
    ess = model.diagnostics()["weights"]["ess_share"]
    if np.isfinite(ess) and ess < 0.1:
        warnings.warn(f"Poor overlap: the weights' effective sample size is {ess:.0%} of n, so a few "
                      "units dominate the curve. Check model.diagnostics(), consider trimming the dose "
                      "range, or try gps=BalancingWeights().", stacklevel=2)
    return model


MIN_GROUP_ROWS = 10


def _check_inputs(X, A, Y, groups):
    """Fail early, with a clear message, on inputs the pipeline cannot handle."""
    n = len(Y)
    if Y.ndim != 1 or A.ndim != 1:
        raise ValueError("A and Y must be one-dimensional.")
    if len(A) != n or len(X) != n:
        raise ValueError(f"X, A and Y must have the same length (got {len(X)}, {len(A)}, {n}).")
    if groups is not None and len(groups) != n:
        raise ValueError(f"groups must have one row per observation (got {len(groups)}, expected {n}).")
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y must be finite (found NaN or inf).")
    if not np.all(np.isfinite(A)):
        raise ValueError("A must be finite (found NaN or inf).")
    if np.ptp(A) == 0:
        raise ValueError("A is constant: there is no variation in the dose to estimate a curve from.")
    if n < 200:
        warnings.warn(f"Only {n} rows: cross-fitted nuisance models and the curve will be very noisy.",
                      stacklevel=3)
    if groups is not None:
        groups = groups.to_frame() if isinstance(groups, pd.Series) else pd.DataFrame(groups)
        if groups.isna().any().any():
            raise ValueError("groups contains missing values.")
        leaf_n = groups.astype(str).agg("\x1f".join, axis=1).value_counts()
        small = int((leaf_n < MIN_GROUP_ROWS).sum())
        if small:
            warnings.warn(f"{small} of {len(leaf_n)} groups have fewer than {MIN_GROUP_ROWS} rows; their curves "
                          "will lean almost entirely on their parent group.", stacklevel=3)


def _diagnostics(model):
    """Overlap and fit checks worth reading before trusting the curves."""
    A, leaf, q = model._diag_data
    nuis = model.nuisances_
    w = nuis.varpi / nuis.pi
    wc, capped = capped_weights(nuis, q)          # the weights actually used
    cap = float(wc.max()) if q is not None else np.inf
    out = {
        "weights": {"median": float(np.median(w)), "p99": float(np.quantile(w, 0.99)),
                    "max_raw": float(w.max()), "cap": float(cap),
                    "share_capped": float(np.mean(capped)),
                    # effective sample size of the capped weights, as a share of n
                    "ess_share": float(wc.sum() ** 2 / (wc ** 2).sum() / len(wc))},
        "dose_range_fitted": (float(model.lo_), float(model.hi_)),
        "penalties": {"smooth": float(model.lam_smooth_),
                      "levels": [float(v) for v in model.lam_levels_],
                      "grid_edges": (float(model.lam_grid.min()), float(model.lam_grid.max()))},
        "edf": float(model.edf_),
    }
    if getattr(model, "first_stage_", None) is not None:
        out["first_stage"] = dict(model.first_stage_)
    if leaf is not None:
        df = pd.DataFrame({"g": leaf, "A": A})
        stats = df.groupby("g").A.agg(n="size", iqr=lambda v: np.subtract(*np.quantile(v, [.75, .25])))
        out["groups"] = {"n_groups": int(len(stats)), "min_rows": int(stats.n.min()),
                         "groups_with_constant_dose": [k.replace("\x1f", "/")
                                                       for k in stats.index[stats.iqr == 0]][:20]}
    return out
