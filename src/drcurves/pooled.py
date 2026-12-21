"""Second stage: hierarchical penalised-spline regression of pseudo-outcomes on A.

Curve for a leaf group (e.g. store s in region r):

    theta_s(a) = B(a) @ (beta_global + b_r + b_s)

Penalty on every deviation block b (each group is shrunk towards its parent):

    lam_smooth * ||D2 b||^2                 smoothness
  + lam_level  * ||b - mean(b)||^2          shrinkage of the group's *shape*
  + lam_int    * K * mean(b)^2              (tiny) shrinkage of the group's *level*

B-splines sum to one, so mean(b) is the group's vertical shift. Penalising level
and shape separately stops large differences in group baselines from weakening
the pooling of shapes. The ridge on shapes is a Gaussian random-effects prior,
i.e. partial pooling. Penalties are tuned by GCV (coordinate search); GCV is
inflated by gamma = 1.4, the value proposed by Kim & Gu (2004) to curb GCV's
tendency to undersmooth, which matters here because pseudo-outcomes are noisy.

Small problems (p <= dense_max coefficients) are solved densely and exactly;
larger ones use a sparse LU factorisation and a Hutchinson estimate of the
effective degrees of freedom, so thousands of groups are feasible.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import splu

DISCRETE_LEVELS = 30   # a dose with at most this many values is evaluated at its values only
SEP = "\x1f"   # path separator for group keys (cannot clash with group names)


def _bspline_basis(x, lo, hi, n_basis, degree=3):
    n_int = n_basis - degree - 1
    inner = np.linspace(lo, hi, n_int + 2)
    t = np.r_[[lo] * degree, inner, [hi] * degree]
    x = np.clip(x, lo, hi - 1e-12 * (hi - lo))
    return BSpline.design_matrix(x, t, degree).toarray()


def _rearrange(v, direction, axis=-1):
    """Sort values along the dose axis into a monotone curve (Chernozhukov, Fernandez-Val and Galichon
    2010), leaving NaN where they are (masked doses outside a group's support)."""
    v = np.array(v, float, copy=True)
    flat = v.reshape(-1, v.shape[-1]) if v.ndim > 1 else v[None, :]
    for row in flat:
        ok = np.isfinite(row)
        srt = np.sort(row[ok])
        row[ok] = srt if direction == "increasing" else srt[::-1]
    return flat.reshape(v.shape) if v.ndim > 1 else flat[0]


class _Factor:
    """Solve A x = b for symmetric positive-definite A, dense or sparse."""

    def __init__(self, A, dense):
        self.dense = dense
        if dense:
            self.c = cho_factor(A.toarray() if sp.issparse(A) else A)
        else:
            self.lu = splu(sp.csc_matrix(A))

    def solve(self, b):
        if self.dense:
            return cho_solve(self.c, b)
        b = b.toarray() if sp.issparse(b) else b
        return self.lu.solve(np.asarray(b, float))


class HierarchicalDoseResponse:
    """Partially pooled dose-response curves.

    The second stage of :func:`fit_dose_response`: regresses pseudo-outcomes on
    the dose with penalised B-splines. With groups, each group's spline
    coefficients are the sum of its ancestors' deviations, and ridge penalties
    on the deviations shrink small groups toward their parent (tuned by GCV).

    Parameters
    ----------
    n_basis : int, default 10
        Number of B-spline basis functions (reduced automatically when the
        dose takes only a few distinct values).
    pooling : {"partial", "none", "complete"}, default "partial"
        ``"partial"``: GCV-tuned shrinkage. ``"none"``: each group on its own,
        only smoothness penalised. ``"complete"``: one curve for everybody.
    lam_grid : array-like, optional
        Candidate penalties for GCV; default 9 values from 1e-2 to 1e6.
    n_sweeps : int, default 2
        Coordinate-descent sweeps over the penalties.
    gcv_gamma : float, default 1.4
        GCV inflation factor (Kim & Gu 2004); above 1 favours smoother fits,
        which matters because pseudo-outcomes are noisy.
    cov_type : {"bayes", "robust_bayes", "sandwich"}, default "bayes"
        Default covariance for intervals. ``"bayes"`` is the posterior
        covariance of the equivalent Bayesian model, as used by mgcv;
        ``"robust_bayes"`` uses a heteroscedasticity-robust data term plus the
        prior term; ``"sandwich"`` ignores penalty bias and is overconfident
        under shrinkage.
    lam_int : float, default 1e-4
        Small ridge on each group's overall level.
    dense_max : int, default 300
        Up to this many coefficients the fit is solved densely and exactly;
        above it, with a sparse LU factorisation.
    n_probes : int, default 40
        Probes for the Hutchinson estimate of the effective degrees of freedom
        in large models.
    outside_support : {"warn", "mask", "ignore"}, default "warn"
        What a group's curve does at doses that group never saw (outside
        ``support(path)``). There, a partially pooled curve is its parent's
        shape plus an offset: an extrapolation for that group. "warn" warns,
        "mask" returns NaN there (and :meth:`optimal_dose` searches only
        inside), "ignore" does neither. Can be changed after fitting.
    support_quantiles : tuple, default (0.01, 0.99)
        Quantiles of a group's own doses that bound its support.
    bounds : tuple, optional
        ``(lo, hi)`` the curve cannot leave, e.g. ``(0, 1)`` for a
        probability. Uncentred curves, draws and band limits are clipped to
        it; clipping never moves the estimate further from a curve inside the
        bounds, and the band keeps its coverage. Set by
        :func:`fit_dose_response` for a binary outcome.
    monotone : {None, "increasing", "decreasing"}, default None
        Make every curve, draw and band monotone by rearrangement: the
        curve's values are sorted along the dose, and the band's lower and
        upper limits are sorted separately (Chernozhukov, Fernandez-Val and
        Galichon 2010). Rearranging never moves the estimate further from a
        true monotone curve, and the sorted band keeps its coverage. Use it
        when the direction is known from outside the data; check it with
        :meth:`shape_test`. Can be changed after fitting, or per call.
    """

    def __init__(self, n_basis=10, pooling="partial", lam_grid=None, n_sweeps=2, gcv_gamma=1.4,
                 cov_type="bayes", lam_int=1e-4, dense_max=300, n_probes=40, outside_support="warn",
                 support_quantiles=(0.01, 0.99), monotone=None, bounds=None):
        self.n_basis = n_basis
        self.pooling = pooling
        self.lam_grid = np.logspace(-2, 6, 9) if lam_grid is None else np.asarray(lam_grid, float)
        self.n_sweeps = n_sweeps
        self.gcv_gamma = gcv_gamma
        self.cov_type = cov_type
        self.lam_int = lam_int
        self.dense_max = dense_max
        self.n_probes = n_probes
        if outside_support not in ("warn", "mask", "ignore"):
            raise ValueError('outside_support must be "warn", "mask" or "ignore".')
        self.outside_support = outside_support
        self.support_quantiles = tuple(support_quantiles)
        self.monotone = monotone
        self.bounds = None if bounds is None else (float(bounds[0]), float(bounds[1]))

    # ---------------------------------------------------------------- design
    def _basis(self, a):
        return _bspline_basis(a, self.lo_, self.hi_, self.K_, self.degree_)

    @staticmethod
    def _path_codes(groups, lvl):
        return groups.iloc[:, : lvl + 1].astype(str).agg(SEP.join, axis=1).to_numpy()

    def _design(self, a, groups):
        B = self._basis(a)
        n, K = B.shape
        blocks = [sp.csr_matrix(B)]
        for lvl, keys in enumerate(self.level_keys_):
            col = self._path_codes(groups, lvl)
            idx = np.array([keys.get(c, -1) for c in col])
            ok = idx >= 0
            rows = np.repeat(np.flatnonzero(ok), K)
            cols = (idx[ok][:, None] * K + np.arange(K)).ravel()
            blocks.append(sp.csr_matrix((B[ok].ravel(), (rows, cols)), shape=(n, len(keys) * K)))
        return sp.hstack(blocks).tocsr()

    def _design_rows(self, V, groups):
        """Like _design, but with each row's basis values replaced by V (n x K)."""
        n, K = V.shape
        blocks = [sp.csr_matrix(V)]
        for lvl, keys in enumerate(self.level_keys_):
            col = self._path_codes(groups, lvl)
            idx = np.array([keys.get(c, -1) for c in col])
            ok = idx >= 0
            rows = np.repeat(np.flatnonzero(ok), K)
            cols = (idx[ok][:, None] * K + np.arange(K)).ravel()
            blocks.append(sp.csr_matrix((V[ok].ravel(), (rows, cols)), shape=(n, len(keys) * K)))
        return sp.hstack(blocks).tocsr()

    def _penalty(self, lam_s, lams):
        K = self.K_
        order = min(2, K - 1)
        D = np.diff(np.eye(K), order, axis=0)
        S = D.T @ D
        J = np.ones((K, K)) / K
        blocks = [sp.csr_matrix(lam_s * S + 1e-8 * np.eye(K))]
        for lam, keys in zip(lams, self.level_keys_):
            blk = lam_s * S + lam * (np.eye(K) - J) + self.lam_int * K * J
            blocks.append(sp.kron(sp.identity(len(keys), format="csr"), sp.csr_matrix(blk)))
        return sp.block_diag(blocks, format="csc")

    # ----------------------------------------------------------------- solve
    def _solve(self, lam_s, lams, rng=None):
        P = self._penalty(lam_s, lams)
        dense = self.p_ <= self.dense_max
        A = self.XtX_ + P
        f = _Factor(A, dense)
        beta = f.solve(self.Xty_)
        rss = self.yty_ - 2 * beta @ self.Xty_ + beta @ (self.XtX_ @ beta)
        if dense:
            edf = float(np.trace(f.solve(self.XtX_.toarray())))
        else:   # Hutchinson: E[z' A^-1 XtX z] with Rademacher z
            rng = np.random.default_rng(0) if rng is None else rng
            Z = rng.choice([-1.0, 1.0], size=(self.p_, self.n_probes))
            edf = float(np.mean(np.sum(Z * f.solve(self.XtX_ @ Z), axis=0)))
        gcv = self.n_ * rss / max(self.n_ - self.gcv_gamma * edf, 1.0) ** 2
        return gcv, beta, f, edf, P

    # ------------------------------------------------------------------- fit
    def fit(self, a, y, groups=None, cluster=None, penalties=None, nuisance_term=None):
        """Fit the pooled curves.

        Parameters
        ----------
        a : array-like
            Dose for each row.
        y : array-like
            Pseudo-outcome (or outcome) for each row.
        groups : DataFrame or Series, optional
            One column per level, top to bottom; one column for flat groups; None
            for one curve.
        cluster : array-like, optional
            Cluster ids for the robust (``"sandwich"`` and ``"robust_bayes"``)
            covariance, e.g. customer id when customers repeat. Don't cluster at
            the level whose curves you report.
        penalties : tuple, optional
            ``(lam_smooth, [lam_level, ...])`` to skip GCV tuning.
        nuisance_term : tuple, optional
            ``(a_grid, q)`` from ``cross_fit_nuisances(..., nuisance_var=True)``.
            Adds the variance from estimating m(a) (Kennedy et al. 2017) to the
            "bayes" and "robust_bayes" covariances.

        Returns
        -------
        HierarchicalDoseResponse
            self.
        """
        a = np.asarray(a, float)
        y = np.asarray(y, float)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(y))):
            raise ValueError("a and y must be finite (found NaN or inf).")
        self.a_ = a
        if groups is not None:
            groups = (groups.to_frame() if isinstance(groups, pd.Series) else pd.DataFrame(groups))
            groups = groups.reset_index(drop=True)
            if len(groups) != len(a):
                raise ValueError("groups must have one row per observation.")
            if groups.isna().any().any():
                raise ValueError("groups contain missing values.")
        n_levels = len(np.unique(a))
        if n_levels < 2:
            raise ValueError("the dose takes a single value; no curve can be estimated.")
        self.K_ = int(min(self.n_basis, max(2, n_levels)))
        self.degree_ = int(min(3, self.K_ - 1))
        self.lo_, self.hi_ = np.quantile(a, [0.005, 0.995])
        if self.hi_ <= self.lo_:
            self.lo_, self.hi_ = a.min(), a.max()
        if self.pooling == "complete" or groups is None:
            self.level_keys_ = []
        else:
            self.level_keys_ = [
                {k: i for i, k in enumerate(pd.unique(self._path_codes(groups, l)))}
                for l in range(groups.shape[1])
            ]
        self.group_names_ = [] if groups is None else [str(c) for c in groups.columns]
        levels = np.unique(a)
        self.levels_ = levels if len(levels) <= DISCRETE_LEVELS else None   # a dose with a few values
        qlo, qhi = self.support_quantiles
        self.support_all_ = (float(np.quantile(a, qlo)), float(np.quantile(a, qhi)))
        self.support_ = {}
        if groups is not None:
            for lvl in range(groups.shape[1]):
                codes = pd.Series(self._path_codes(groups, lvl))
                for key, rows in codes.groupby(codes).groups.items():
                    v = a[np.asarray(rows)]
                    self.support_[key] = (float(np.quantile(v, qlo)), float(np.quantile(v, qhi)), len(v))
        X = self._design(a, groups)
        self.level_counts_ = [np.bincount([keys[c] for c in self._path_codes(groups, l)], minlength=len(keys))
                              for l, keys in enumerate(self.level_keys_)]
        self.n_ = len(y)
        self.p_ = X.shape[1]
        self._Xd = X                     # design, kept for the estimator's row weights (sensitivity)
        self.XtX_ = (X.T @ X).tocsc()
        self.Xty_ = X.T @ y
        self.yty_ = float(y @ y)

        L = len(self.level_keys_)
        if penalties is not None:
            lam_s, lams = penalties[0], list(penalties[1])[:L]
        else:
            lam_s = 1.0
            lams = [1e-4 if self.pooling == "none" else 10.0] * L
            tune_levels = self.pooling == "partial"
            for _ in range(self.n_sweeps):
                lam_s = min(self.lam_grid, key=lambda v: self._solve(v, lams)[0])
                if tune_levels:
                    for l in range(L):
                        def crit(v, l=l):
                            trial = list(lams)
                            trial[l] = v
                            return self._solve(lam_s, trial)[0]
                        lams[l] = min(self.lam_grid, key=crit)
            # Only the lower edge is a problem: the curve may be under-smoothed or groups not pooled
            # enough. The upper edge means a straight line (smoothness) or complete pooling (levels),
            # both legitimate fits, so it isn't worth a warning on every fit.
            low = self.lam_grid.min()
            tuned = [lam_s] + (lams if tune_levels else [])
            if any(v <= low for v in tuned):
                warnings.warn(f"A tuned penalty hit the lower edge of lam_grid ({low:g}): the curve may "
                              f"be under-smoothed (lam_smooth={lam_s:g}, levels={[float(v) for v in lams]}). "
                              "Consider a lam_grid with smaller values.", stacklevel=2)
        self.lam_smooth_, self.lam_levels_ = lam_s, lams
        self.gcv_, self.coef_, self._f, self.edf_, self._P = self._solve(lam_s, lams)

        r = y - X @ self.coef_
        if cluster is None:
            self._meat = (X.T @ X.multiply(r[:, None] ** 2)).tocsc()
        else:
            codes = pd.factorize(np.asarray(cluster))[0]
            S = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
            U = (S @ X.multiply(r[:, None])).tocsr()
            G = U.shape[0]
            self._meat = (U.T @ U * (G / max(G - 1, 1))).tocsc()
        self.sigma2_ = float(r @ r / max(self.n_ - self.edf_, 1.0))
        self._nmeat = None
        if nuisance_term is not None and nuisance_term[1] is not None:
            tg, q = np.asarray(nuisance_term[0], float), np.asarray(nuisance_term[1], float)
            wq = np.gradient(tg)                                   # trapezoid-like weights on the grid
            V = q @ (wq[:, None] * self._basis(tg))                # (n, K): integral of B(t)(mu - m)varpi
            Vx = self._design_rows(V, groups)                      # expanded into each row's blocks
            self._nmeat = (Vx.T @ Vx).tocsc()
        self._cov_cache = {}
        return self

    # ------------------------------------------------------------ covariance
    def _cov(self, idx, cov_type=None):
        """Covariance of coef_[idx] under the chosen covariance type."""
        ct = cov_type or self.cov_type
        key = (tuple(idx), ct)
        if key not in self._cov_cache:
            E = np.zeros((self.p_, len(idx)))
            E[idx, np.arange(len(idx))] = 1.0
            Z = self._f.solve(E)                       # columns idx of A^-1
            if ct == "bayes":
                C = self.sigma2_ * Z[idx, :]
            elif ct == "sandwich":
                C = Z.T @ (self._meat @ Z)
            elif ct == "robust_bayes":
                C = Z.T @ (self._meat @ Z) + self.sigma2_ * Z.T @ (self._P @ Z)
            else:
                raise ValueError(f"unknown cov_type {ct!r}")
            if self._nmeat is not None and ct in ("bayes", "robust_bayes"):
                C = C + Z.T @ (self._nmeat @ Z)       # variance from estimating m(a)
            self._cov_cache[key] = (C + C.T) / 2
        return self._cov_cache[key]

    # ---------------------------------------------------------- prediction rows
    def _finish(self, v, direction, centre):
        """Rearrange into a monotone curve, then clip to the bounds (uncentred values only)."""
        if direction is not None:
            v = _rearrange(v, direction)
        if self.bounds is not None and not centre:
            v = np.clip(v, *self.bounds)
        return v

    def _shape(self, monotone, a_grid):
        """The direction to impose: the call's ``monotone``, else the model's (False turns it off)."""
        d = self.monotone if monotone is None else (monotone or None)
        if d not in (None, "increasing", "decreasing"):
            raise ValueError('monotone must be None, False, "increasing" or "decreasing".')
        if d is not None and np.any(np.diff(np.asarray(a_grid, float)) <= 0):
            raise ValueError("a monotone curve needs a_grid in increasing order.")
        return d

    # ----------------------------------------------------------- diagnostics
    def _need_uncertainty(self, what):
        if getattr(self, "estimator_", "dr") == "plugin":
            raise ValueError(f"{what} needs the curve's uncertainty, which estimator='plugin' (the "
                             "S-learner) does not provide; use bootstrap_curves(..., estimator='plugin').")

    def _need_fit_data(self):
        if not hasattr(self, "_diag_data"):
            raise AttributeError("diagnostics need the nuisances and inputs; fit with "
                                 "drcurves.fit_dose_response rather than HierarchicalDoseResponse.fit.")

    def diagnostics(self):
        """Overlap and fit checks as a dict; see :func:`drcurves.report` for a readable version."""
        self._need_fit_data()
        from . import _diagnostics
        return _diagnostics(self)

    def report(self, verbose=True):
        """Every check, marked ok / warn / info. See :func:`drcurves.report`."""
        self._need_fit_data()
        from .diagnose import report
        return report(self, verbose)

    def balance(self, threshold=0.1):
        """Each confounder's link to the dose before and after weighting. See :func:`drcurves.balance`."""
        self._need_fit_data()
        from .diagnose import balance
        return balance(self, threshold)

    def overlap_by_dose(self, n_bins=10):
        """Effective sample size within bands of the dose. See :func:`drcurves.overlap_by_dose`."""
        self._need_fit_data()
        from .diagnose import overlap_by_dose
        return overlap_by_dose(self, n_bins)

    def nuisance_fit(self):
        """Out-of-fold fit and calibration of the nuisance models. See :func:`drcurves.nuisance_fit`."""
        self._need_fit_data()
        from .diagnose import nuisance_fit
        return nuisance_fit(self)

    def confounder_map(self, threshold=0.01, n_repeats=3):
        """Importance of each variable for the dose and the outcome. See :func:`drcurves.confounder_map`."""
        self._need_fit_data()
        from .diagnose import confounder_map
        return confounder_map(self._X_diag, self._diag_data[0], self._Y, names=self._feature_names,
                              categorical_features=self._model_cat, threshold=threshold,
                              n_repeats=n_repeats, binary=self.outcome_ == "binary", **self._fit_opts)

    def sensitivity(self, a_grid=None, r2_y=0.05, r2_a=0.05, rho=1.0, path=None, centre=True, level=0.95):
        """Bias bounds for a hidden confounder of given strength. See :func:`drcurves.sensitivity`."""
        self._need_fit_data()
        from .sensitivity import sensitivity
        return sensitivity(self, a_grid, r2_y, r2_a, rho, path, centre, level)

    def robustness_value(self, a_from, a_to, path=None, rho=1.0, level=None):
        """Strength of hidden confounder that explains a contrast away. See :func:`drcurves.robustness_value`."""
        self._need_fit_data()
        from .sensitivity import robustness_value
        return robustness_value(self, a_from, a_to, path, rho, level)

    def group_curves(self, level=-1, n_points=50, reference="low", band="simultaneous", ci=0.95,
                     n_draws=4000, include_overall=False, seed=0, doses=None):
        """Each group's curve and its change from a reference dose, as tables. See :func:`drcurves.group_curves`."""
        from .groups import group_curves
        return group_curves(self, level, n_points, reference, band, ci, n_draws, include_overall, seed, doses)

    def benchmark(self, features, k=1.0):
        """Partial R-squared of observed confounders. See :func:`drcurves.benchmark`."""
        self._need_fit_data()
        from .sensitivity import benchmark
        return benchmark(self, features, k, **self._fit_opts)

    def row_weights(self, a_grid, path=None, centre=False):
        """How much each row's pseudo-outcome moves the curve: the curve is ``W.T @ y``.

        Parameters
        ----------
        a_grid : array-like
            Doses.
        path : tuple, optional
            Group path; see :meth:`curve`.
        centre : bool, default False
            Weights for the shape.

        Returns
        -------
        ndarray
            Shape ``(n, len(a_grid))``, at the fitted penalties.
        """
        M, idx = self._rows(a_grid, path, centre)
        E = np.zeros((self.p_, len(idx)))
        E[idx, np.arange(len(idx))] = 1.0
        Z = self._f.solve(E)                           # columns idx of (X'X + P)^-1
        return np.asarray(self._Xd @ (Z @ M.T))

    # --------------------------------------------------------------- support
    def support(self, path=None):
        """Dose range a group's own data covers.

        Parameters
        ----------
        path : tuple, optional
            Group path. None gives the range of all doses. An unseen group
            falls back to its deepest known parent.

        Returns
        -------
        lo, hi : float
            The ``support_quantiles`` of the group's doses (or of all doses).
        """
        lo, hi = self.support_all_
        if path is not None:
            path = path if isinstance(path, (tuple, list)) else (path,)
            for lvl in range(min(len(path), len(self.level_keys_))):
                key = SEP.join(map(str, path[: lvl + 1]))
                if key not in self.support_:
                    break
                lo, hi = self.support_[key][:2]
        # never beyond the range the splines were fitted on (0.5%-99.5% of all doses)
        return max(lo, float(self.lo_)), min(hi, float(self.hi_))

    def grid(self, path=None, n=100):
        """Doses across a group's own support; see :meth:`support`.

        Evenly spaced for a continuous dose; for a dose with at most 30
        distinct values (price points, bonus tiers), the observed values
        inside the support, since the curve between them was never seen.

        Parameters
        ----------
        path : tuple, optional
            Group path.
        n : int, default 100
            Number of doses (continuous dose only).

        Returns
        -------
        ndarray
        """
        lo, hi = self.support(path)
        if getattr(self, "levels_", None) is not None:
            return self.levels_[(self.levels_ >= lo - 1e-12) & (self.levels_ <= hi + 1e-12)]
        return np.linspace(lo, hi, n)

    def supports(self, level=-1):
        """Each group's support at one level, as a DataFrame.

        Parameters
        ----------
        level : int, default -1
            Hierarchy level (0 = top, -1 = the leaves).

        Returns
        -------
        pandas.DataFrame
            One row per group: ``path``, ``lo``, ``hi``, ``n`` and
            ``share_of_range`` (its width over that of all doses, same quantiles).
        """
        if not self.level_keys_:
            return pd.DataFrame(columns=["path", "lo", "hi", "n", "share_of_range"])
        keys = self.level_keys_[level]
        rows = [(tuple(k.split(SEP)), *self.support_[k]) for k in keys]
        df = pd.DataFrame(rows, columns=["path", "lo", "hi", "n"])
        lo, hi = self.support_all_
        df["share_of_range"] = (df.hi - df.lo) / max(hi - lo, 1e-12)
        return df

    def _outside(self, a_grid, path):
        """Mask of doses outside the group's support (all False for the global curve)."""
        a_grid = np.atleast_1d(np.asarray(a_grid, float))
        if path is None or not self.level_keys_:
            return np.zeros(len(a_grid), bool)
        lo, hi = self.support(path)
        span = max(hi - lo, 1e-12)
        return (a_grid < lo - 1e-9 * span) | (a_grid > hi + 1e-9 * span)

    def _check_support(self, a_grid, path, policy, quiet=False, stacklevel=4):
        """Outside-support mask under ``policy``; warns when the policy is "warn"."""
        if policy == "ignore":
            return np.zeros(len(np.atleast_1d(a_grid)), bool)
        out = self._outside(a_grid, path)
        if out.any() and policy == "warn" and not quiet:
            p = tuple(path) if isinstance(path, (tuple, list)) else (path,)
            lo, hi = self.support(p)
            warnings.warn(f"{out.sum()} of {len(out)} doses lie outside the doses {' / '.join(map(str, p))} "
                          f"observed [{lo:.4g}, {hi:.4g}]; its curve there is an extrapolation. Use "
                          f'model.grid({p!r}), or outside_support="mask".', stacklevel=stacklevel)
        return out

    def _rows(self, a_grid, path=None, centre=False):
        """Rows of the linear map from coefficients to the curve: (M_idx, idx)."""
        a_grid = np.atleast_1d(np.asarray(a_grid, float))
        out = (a_grid < self.lo_ - 1e-9) | (a_grid > self.hi_ + 1e-9)
        if out.any():
            warnings.warn(f"{out.sum()} dose value(s) lie outside the fitted range "
                          f"[{self.lo_:.4g}, {self.hi_:.4g}] (0.5%-99.5% of observed doses); "
                          "the curve is held flat there and is an extrapolation.", stacklevel=3)
        B = self._basis(a_grid)
        K = self.K_
        sel = [np.arange(K)]
        offset = K
        if path is not None and not isinstance(path, (tuple, list)):
            path = (path,)
        self._last_unseen = []
        for lvl, keys in enumerate(self.level_keys_):
            if path is not None and lvl < len(path):
                key = SEP.join(map(str, path[: lvl + 1]))
                if key in keys:
                    sel.append(offset + keys[key] * K + np.arange(K))
                else:
                    self._last_unseen.append(lvl)
            offset += len(keys) * K
        idx = np.concatenate(sel)
        M = np.hstack([B] * len(sel))
        if centre:
            M = M - M.mean(0, keepdims=True)
        return M, idx

    def _new_group_cov(self, a_grid, centre, unseen):
        """Extra covariance (len(a_grid) x len(a_grid)) for groups with no data at some level.

        A new group's deviation from its parent is unknown, so its band adds the spread of the
        deviations between groups at that level. The spread is estimated from the fitted
        deviations of the better-observed half of the groups (by row count), whose estimates
        are shrunk least; the penalty-implied prior alone was far too narrow in our checks."""
        if not unseen:
            return 0.0
        K = self.K_
        B = self._basis(np.atleast_1d(np.asarray(a_grid, float)))
        if centre:
            B = B - B.mean(0, keepdims=True)
        C = 0.0
        offset = K
        for lvl, keys in enumerate(self.level_keys_):
            if lvl in unseen:
                b = self.coef_[offset: offset + len(keys) * K].reshape(len(keys), K)
                n = self.level_counts_[lvl]
                big = n >= np.median(n)
                if big.sum() >= 3:
                    C = C + B @ np.cov(b[big], rowvar=False) @ B.T
            offset += len(keys) * K
        return C

    # --------------------------------------------------------------- predict
    def curve(self, a_grid, path=None, centre=False, cov_type=None, predictive=True, monotone=None):
        """Curve and pointwise standard errors for a group path.

        Parameters
        ----------
        a_grid : array-like
            Doses at which to evaluate the curve.
        path : tuple, optional
            Group path, top to bottom, e.g. ``("north", "store_17")``. None returns
            the global block. Under partial pooling that is a shrinkage-weighted
            "typical group" curve, not the population average E[Y(a)]; for the
            population curve fit with ``groups=None``. Unknown levels fall back to
            their parent (a new store gets its region's curve).
        centre : bool, default False
            Return the shape: the curve minus its mean over ``a_grid``.
        cov_type : str, optional
            Override the model's ``cov_type``.
        predictive : bool, default True
            For an unseen group, also include the spread between groups at that
            level, drawn from the fitted random-effects prior, so a new store's
            band is wider than its region's.
        monotone : {None, False, "increasing", "decreasing"}, optional
            Rearrange into a monotone curve; None uses the model's ``monotone``,
            False turns it off. The standard errors are those of the
            unconstrained curve: for intervals use :meth:`band`.

        Returns
        -------
        est : ndarray
            The curve at ``a_grid``.
        se : ndarray
            Pointwise standard errors.
        """
        d = self._shape(monotone, a_grid)
        est, se = self._curve(a_grid, path, centre, cov_type, predictive, self.outside_support)
        return self._finish(est, d, centre), se

    def _curve(self, a_grid, path, centre, cov_type, predictive, policy, quiet=False, stacklevel=5):
        out = self._check_support(a_grid, path, policy, quiet, stacklevel)
        M, idx = self._rows(a_grid, path, centre)
        est = M @ self.coef_[idx]
        var = np.einsum("ij,jk,ik->i", M, self._cov(idx, cov_type), M)
        extra = self._new_group_cov(a_grid, centre, self._last_unseen) if predictive else 0.0
        if np.ndim(extra):
            var = var + np.diag(extra)
            if not centre:
                warnings.warn("A new group's overall level is left almost free by the model, so its "
                              "uncentred band is very wide; use centre=True to compare shapes.", stacklevel=stacklevel - 1)
        se = np.sqrt(np.maximum(var, 0))
        if getattr(self, "estimator_", "dr") == "plugin":
            se = np.full(len(est), np.nan)           # no analytic uncertainty for the S-learner
        if policy == "mask" and out.any():
            est, se = est.copy(), se.copy()
            est[out] = np.nan
            se[out] = np.nan
        return est, se

    def draws(self, a_grid, path=None, n_draws=4000, centre=False, cov_type=None, seed=0, predictive=True,
              monotone=None):
        """Curves drawn from N(coef, cov).

        Parameters
        ----------
        a_grid : array-like
            Doses at which to evaluate the curves.
        path : tuple, optional
            Group path; see :meth:`curve`.
        n_draws : int, default 4000
            Number of curves.
        centre : bool, default False
            Centre each curve over ``a_grid``.
        cov_type : str, optional
            Override the model's ``cov_type``.
        seed : int, default 0
            Random seed.
        predictive : bool, default True
            For unseen groups, add the between-group spread (see :meth:`curve`).

        Returns
        -------
        ndarray
            Array of shape ``(n_draws, len(a_grid))``.
        """
        d = self._shape(monotone, a_grid)
        out = self._draws(a_grid, path, n_draws, centre, cov_type, seed, predictive, self.outside_support)
        return self._finish(out, d, centre)

    def _draws(self, a_grid, path, n_draws, centre, cov_type, seed, predictive, policy, quiet=False):
        out = self._check_support(a_grid, path, policy, quiet, stacklevel=5)
        M, idx = self._rows(a_grid, path, centre)
        C = M @ self._cov(idx, cov_type) @ M.T
        if predictive:
            C = C + self._new_group_cov(a_grid, centre, self._last_unseen)
        w, V = np.linalg.eigh((C + C.T) / 2)
        Lc = V * np.sqrt(np.maximum(w, 0))
        z = np.random.default_rng(seed).standard_normal((n_draws, len(w)))
        d = M @ self.coef_[idx] + z @ Lc.T
        if getattr(self, "estimator_", "dr") == "plugin":
            d = np.full_like(d, np.nan)
        if policy == "mask" and out.any():
            d[:, out] = np.nan
        return d

    def band(self, a_grid, path=None, level=0.95, simultaneous=True, centre=False,
             cov_type=None, n_draws=10000, seed=0, critical=None, monotone=None):
        """Confidence band for a curve.

        Parameters
        ----------
        a_grid : array-like
            Doses at which to evaluate the band.
        path : tuple, optional
            Group path; see :meth:`curve`.
        level : float, default 0.95
            Coverage level.
        simultaneous : bool, default True
            Use a sup-t critical value (the 95th percentile of the largest
            standardised deviation across the grid), so the band holds for the
            whole curve at once. That's what you need for statements like "the
            curve peaks between x and y". False gives pointwise bands.
        centre : bool, default False
            Band for the shape (curve minus its mean over ``a_grid``).
        cov_type : str, optional
            Override the model's ``cov_type``.
        n_draws : int, default 10000
            Draws used for the sup-t critical value.
        seed : int, default 0
            Random seed.
        critical : float, optional
            Use this critical value instead, multiplying the standard errors
            (e.g. the calibrated value from :func:`coverage_check`).

        Returns
        -------
        est, lo, hi : ndarray
            The curve and the band's lower and upper limits.
        critical : float
            The critical value used.
        """
        d = self._shape(monotone, a_grid)
        est, lo, hi, crit = self._band(a_grid, path, level, simultaneous, centre, cov_type, n_draws, seed,
                                       critical, self.outside_support)
        return self._finish(est, d, centre), self._finish(lo, d, centre), self._finish(hi, d, centre), crit

    def _band(self, a_grid, path, level, simultaneous, centre, cov_type, n_draws, seed, critical, policy):
        est, se = self._curve(a_grid, path, centre, cov_type, True, policy, stacklevel=6)
        if getattr(self, "estimator_", "dr") == "plugin":
            nan = np.full(len(est), np.nan)
            return est, nan, nan, float("nan")
        if critical is not None:      # e.g. calibrated by coverage_check on your data
            return est, est - critical * se, est + critical * se, float(critical)
        if simultaneous:
            d = self._draws(a_grid, path, n_draws, centre, cov_type, seed, True, policy, quiet=True) - est
            crit = float(np.quantile(np.nanmax(np.abs(d) / np.maximum(se, 1e-12), axis=1), level))
        else:
            from scipy.stats import norm
            crit = float(norm.ppf(0.5 + level / 2))
        return est, est - crit * se, est + crit * se, crit

    def contrast(self, a_from, a_to, path=None, path_to=None, cov_type=None):
        """Difference between two points on the curves, with its standard error.

        Returns theta_path_to(a_to) - theta_path(a_from). On the same path this is
        the effect of moving the dose from ``a_from`` to ``a_to``. On different
        paths at the same dose, it's how two groups differ at that dose.

        Parameters
        ----------
        a_from, a_to : float
            The two doses.
        path : tuple, optional
            Group path for ``a_from``; see :meth:`curve`.
        path_to : tuple, optional
            Group path for ``a_to``; defaults to ``path``.
        cov_type : str, optional
            Override the model's ``cov_type``.

        Returns
        -------
        est : float
            The difference.
        se : float
            Its standard error.
        """
        path_to = path if path_to is None else path_to
        policy = self.outside_support
        bad = [str(a) for a, p in ((a_from, path), (a_to, path_to))
               if policy != "ignore" and self._outside([a], p)[0]]
        if bad and policy == "mask":
            return float("nan"), float("nan")
        if bad and policy == "warn":
            warnings.warn(f"contrast uses dose(s) {', '.join(bad)} outside the doses that group observed; "
                          "an extrapolation (see model.support(path)).", stacklevel=2)
        M1, i1 = self._rows([a_from], path)
        M2, i2 = self._rows([a_to], path_to)
        idx = np.union1d(i1, i2)
        m = np.zeros(len(idx))
        np.add.at(m, np.searchsorted(idx, i2), M2[0])
        np.add.at(m, np.searchsorted(idx, i1), -M1[0])
        return float(m @ self.coef_[idx]), float(np.sqrt(max(m @ self._cov(idx, cov_type) @ m, 0)))

    def plot(self, a_grid=None, paths=(None,), labels=None, band="pointwise", level=0.95, centre=False,
             truth=None, rug=True, ax=None, cov_type=None, monotone=None):
        """Plot one or more curves with their bands (needs matplotlib).

        A group's curve is drawn solid over the doses that group observed
        (:meth:`support`) and dotted, with a fainter band, beyond them. With
        one path and no ``a_grid``, only that group's support is drawn.

        Parameters
        ----------
        a_grid : array-like, optional
            Doses to plot; default the fitted dose range.
        paths : sequence of tuples, default (None,)
            Group paths to draw, e.g. ``[None]`` or ``[("north",), ("north", "s17")]``.
        labels : sequence of str, optional
            Legend labels, one per path.
        band : {"pointwise", "simultaneous", None}, default "pointwise"
            Which band to shade.
        level : float, default 0.95
            Band coverage level.
        centre : bool, default False
            Plot shapes (each curve minus its mean).
        truth : callable, optional
            ``a -> true curve``, drawn dashed (for simulations).
        rug : bool, default True
            Tick marks along the x axis at the observed doses.
        ax : matplotlib Axes, optional
            Axes to draw on.
        cov_type : str, optional
            Override the model's ``cov_type``.
        monotone : {None, False, "increasing", "decreasing"}, optional
            See :meth:`curve`.

        Returns
        -------
        matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt
        paths = list(paths)
        if a_grid is None:
            a_grid = self.grid(paths[0] if len(paths) == 1 else None)
        a_grid = np.asarray(a_grid, float)
        shape = self._shape(monotone, a_grid)
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.2))
        colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#7c5cd6", "#d64a8a", "#5b6b7f", "#0f9fb8"]
        labels = labels or [("Estimated curve" if p is None else " / ".join(map(str, p))) for p in paths]
        policy = self.outside_support
        for i, (p, lab) in enumerate(zip(paths, labels)):
            col = colors[i % len(colors)]
            # computed everywhere, then marked as extrapolation below
            if band is None:
                est, _ = self._curve(a_grid, p, centre, cov_type, True, "ignore")
            else:
                est, lo, hi, _ = self._band(a_grid, p, level, band == "simultaneous", centre, cov_type,
                                            10000, 0, None, "ignore")
                lo, hi = self._finish(lo, shape, centre), self._finish(hi, shape, centre)
            est = self._finish(est, shape, centre)
            out = self._outside(a_grid, p) if policy != "ignore" else np.zeros(len(a_grid), bool)
            ins = ~out
            if policy == "mask":
                est = np.where(out, np.nan, est)
            # widen the solid part by one grid point so it meets the dotted part without a gap
            solid = ins | np.r_[ins[1:], False] | np.r_[False, ins[:-1]]
            if band is not None:
                if policy != "mask" and out.any():
                    ax.fill_between(a_grid, lo, hi, color=col, alpha=0.06, linewidth=0)
                ax.fill_between(a_grid, lo, hi, where=solid, color=col, alpha=0.15, linewidth=0)
            if policy != "mask" and out.any():
                ax.plot(a_grid, est, color=col, linewidth=1.4, linestyle=(0, (1, 2)))
            ax.plot(a_grid, np.where(solid, est, np.nan), color=col, linewidth=2, label=lab)
        if truth is not None:
            t = np.asarray(truth(a_grid), float)
            ax.plot(a_grid, t - t.mean() if centre else t, color="#111827", linewidth=1.6,
                    linestyle=(0, (5, 4)), label="Truth")
        if rug and getattr(self, "a_", None) is not None:
            a = self.a_[(self.a_ >= a_grid.min()) & (self.a_ <= a_grid.max())]
            a = np.random.default_rng(0).choice(a, min(len(a), 2000), replace=False)
            ax.plot(a, np.full(len(a), 0.0), "|", color="#6b7280", alpha=0.25, markersize=8,
                    transform=ax.get_xaxis_transform())
        ax.set_xlabel("Dose")
        ax.set_ylabel("Outcome (centred)" if centre else "Outcome")
        ax.grid(True, color="#e5e7eb", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if len(paths) > 1 or truth is not None:
            ax.legend(frameon=False)
        return ax

    def shape_test(self, direction, a_grid=None, path=None, level=0.95, n_draws=10000, seed=0):
        """Is a monotone curve consistent with the data?

        Checks whether any monotone curve fits inside the simultaneous band of
        the unconstrained curve. The band contains the true curve with
        probability ``level``, so if no monotone curve fits, monotonicity is
        rejected at ``1 - level``. Failing to reject is not proof: with a wide
        band, many shapes fit.

        Parameters
        ----------
        direction : {"increasing", "decreasing"}
            The shape to test.
        a_grid : array-like, optional
            Doses, in increasing order; default ``grid(path)``.
        path : tuple, optional
            Group path; see :meth:`curve`.
        level : float, default 0.95
            Band level.
        n_draws : int, default 10000
            Draws for the band's critical value.
        seed : int, default 0
            Random seed.

        Returns
        -------
        dict
            ``consistent`` (a monotone curve fits in the band), ``first_violation``
            (the dose where none can, else None) and ``largest_reversal`` (the
            estimate's largest move against ``direction``, in outcome units).
        """
        self._need_uncertainty("shape_test")
        if direction not in ("increasing", "decreasing"):
            raise ValueError('direction must be "increasing" or "decreasing".')
        a_grid = self.grid(path) if a_grid is None else np.asarray(a_grid, float)
        self._shape(direction, a_grid)                              # checks the grid's order
        est, lo, hi, _ = self.band(a_grid, path, level, True, False, None, n_draws, seed, monotone=False)
        ok = np.isfinite(est)
        g, est, lo, hi = a_grid[ok], est[ok], lo[ok], hi[ok]
        if direction == "decreasing":                               # test -f for increasing
            est, lo, hi = -est, -hi, -lo
        f, first = -np.inf, None
        for i in range(len(g)):                                     # lowest increasing path in the band
            f = max(f, lo[i])
            if f > hi[i]:
                first = float(g[i])
                break
        reversal = float(np.max(np.maximum.accumulate(est) - est))
        return {"consistent": first is None, "first_violation": first, "largest_reversal": reversal}

    def optimal_dose(self, a_grid, path=None, level=0.95, n_draws=4000, maximize=True,
                     cov_type=None, seed=0, within_support=None):
        """Dose that maximises (or minimises) the curve, with an interval.

        The interval comes from the argmax across curves drawn from the model.

        Parameters
        ----------
        a_grid : array-like
            Candidate doses.
        path : tuple, optional
            Group path; see :meth:`curve`.
        level : float, default 0.95
            Interval level.
        n_draws : int, default 4000
            Number of curve draws.
        maximize : bool, default True
            False finds the minimum.
        cov_type : str, optional
            Override the model's ``cov_type``.
        seed : int, default 0
            Random seed.
        within_support : bool, optional
            Search only the doses this group observed (:meth:`support`).
            With a monotone model the optimum is an end of the range; weigh
            the curve against the dose's cost instead.
            Default True unless ``outside_support="ignore"``: an optimum a
            store never tried is an extrapolation. True always restricts the
            search, whatever ``outside_support`` is.

        Returns
        -------
        dict
            ``dose`` (the optimum of the fitted curve), ``lo`` and ``hi`` (the
            interval), ``support`` (the range searched), ``at_edge`` (share of draws whose optimum is at an end of
            ``a_grid``; if large, the optimum may lie outside the data) and
            ``draws`` (the optimum in each draw).
        """
        self._need_uncertainty("optimal_dose")
        a_grid = np.asarray(a_grid, float)
        if within_support is None:
            within_support = self.outside_support != "ignore"
        if within_support:
            keep = ~self._outside(a_grid, path)
            if keep.sum() < 2:
                raise ValueError("fewer than 2 grid doses lie inside this group's support; "
                                 "use model.grid(path).")
            a_grid = a_grid[keep]
        d = self.draws(a_grid, path, n_draws, False, cov_type, seed)
        pick = np.argmax if maximize else np.argmin
        idx = pick(d, axis=1)
        est, _ = self.curve(a_grid, path)
        lo, hi = np.quantile(a_grid[idx], [(1 - level) / 2, (1 + level) / 2])
        at_edge = float(np.mean((idx == 0) | (idx == len(a_grid) - 1)))
        return {"dose": float(a_grid[pick(est)]), "lo": float(lo), "hi": float(hi),
                "support": (float(a_grid.min()), float(a_grid.max())),
                "at_edge": at_edge, "draws": a_grid[idx]}
