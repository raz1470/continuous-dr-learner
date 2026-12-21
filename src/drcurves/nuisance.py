"""Nuisance models: generalised propensity score (conditional treatment density)
and cross-fitted pieces needed for doubly robust dose-response pseudo-outcomes.

Notation follows Kennedy, Ma, McHugh & Small (2017, JRSS-B):
    mu(x, a)      = E[Y | X=x, A=a]                (outcome model)
    pi(a | x)     = conditional density of A given X  (generalised propensity score)
    varpi(a)      = int pi(a | x) dP(x)            (marginal treatment density)
    m(a)          = int mu(x, a) dP(x)             (plug-in dose-response)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import gaussian_kde, norm
from joblib import Parallel, delayed

from .models import default_classifier, default_model
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import KFold, cross_val_predict
import pandas as pd


class GPS(BaseEstimator):
    """Location-scale model for the density of a continuous dose given X.

    Models ``A = m(X) + s(X) * e``, with the density of ``e`` estimated by KDE
    or assumed Gaussian. Gives density-based weights (Kennedy et al. 2017).

    Parameters
    ----------
    mean_model : sklearn regressor, optional
        Model for E[A | X]. Default :func:`default_model` (boosting alone gave
        unstable weights in our simulations).
    scale_model : sklearn regressor, optional
        Model for ``E[|A - m(X)| | X]``. Ignored if ``heteroscedastic=False``.
        Absolute residuals are far less noisy than log squared residuals,
        which produce near-zero scales and exploding weights.
    heteroscedastic : bool, default True
        Model s(X) (True) or use a constant scale (False).
    residual : {"kde", "gaussian"}, default "kde"
        Non-parametric shape for ``e``, or Gaussian.
    categorical_features : list of int, optional
        Column indices treated as categorical by the default models.
    n_jobs : int, optional
        Parallel jobs for the default models.
    random_state : int, default 0
        Seed for the default models.
    """

    def __init__(self, mean_model=None, scale_model=None, heteroscedastic=True,
                 residual="kde", categorical_features=None, n_jobs=None, random_state=0):
        self.mean_model = mean_model
        self.scale_model = scale_model
        self.heteroscedastic = heteroscedastic
        self.residual = residual
        self.categorical_features = categorical_features
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, A):
        """Fit the dose mean and scale models and the residual density.

        Parameters
        ----------
        X : array-like
            Confounders (numeric).
        A : array-like
            Dose.

        Returns
        -------
        GPS
            self.
        """
        A = np.asarray(A, float)
        mm = self.mean_model if self.mean_model is not None else default_model(
            self.categorical_features, n_jobs=self.n_jobs, random_state=self.random_state)
        # out-of-fold residuals so the scale/shape are not shrunk by overfitting
        r = A - cross_val_predict(clone(mm), X, A, cv=KFold(2, shuffle=True, random_state=self.random_state))
        self.mean_model_ = clone(mm).fit(X, A)
        if self.heteroscedastic:
            sm = self.scale_model if self.scale_model is not None else default_model(
                self.categorical_features, n_jobs=self.n_jobs, random_state=self.random_state)
            self.scale_model_ = clone(sm).fit(X, np.abs(r))
            self.scale_floor_ = 0.25 * np.mean(np.abs(r))
            s = self._raw_scale(X)
            self.scale_const_ = np.sqrt(np.mean((r / s) ** 2))  # calibrate so Var(e)=1
        else:
            self.scale_const_ = np.std(r)
        e = r / self._scale(X)
        if self.residual == "kde":
            kde = gaussian_kde(e)
            self.z_grid_ = np.linspace(e.min() - 1.0, e.max() + 1.0, 2001)
            self.f_grid_ = kde(self.z_grid_)
        return self

    def _raw_scale(self, X):
        return np.maximum(self.scale_model_.predict(X), self.scale_floor_)

    def _scale(self, X):
        if self.heteroscedastic:
            return self.scale_const_ * self._raw_scale(X)
        return np.full(len(X), self.scale_const_)

    def density(self, X, a):
        """Density of the dose given X, row by row.

        Parameters
        ----------
        X : array-like
            Confounders (numeric).
        a : array-like
            Dose for each row.

        Returns
        -------
        ndarray
            pi(a_i | x_i) for each row.
        """
        s = self._scale(X)
        z = (np.asarray(a, float) - self.mean_model_.predict(X)) / s
        if self.residual == "kde":
            # defensive mixture: KDE shape in the body, Gaussian tails beyond the data
            f = 0.9 * np.interp(z, self.z_grid_, self.f_grid_, left=0.0, right=0.0) + 0.1 * norm.pdf(z)
        else:
            f = norm.pdf(z)
        return np.maximum(f / s, 1e-12)

    def pit(self, X, a):
        """Probability integral transform: the model's CDF of the dose at each row's own dose.

        Uniform on (0, 1) when the dose model is calibrated. Uses the same
        residual distribution as :meth:`density` (KDE body, Gaussian tails).

        Parameters
        ----------
        X : array-like
            Confounders (numeric).
        a : array-like
            Dose for each row.

        Returns
        -------
        ndarray
            F(a_i | x_i) for each row.
        """
        z = (np.asarray(a, float) - self.mean_model_.predict(X)) / self._scale(X)
        if self.residual == "kde":
            F = np.cumsum(self.f_grid_)
            F = F / F[-1]
            return 0.9 * np.interp(z, self.z_grid_, F, left=0.0, right=1.0) + 0.1 * norm.cdf(z)
        return norm.cdf(z)


class DiscreteGPS(BaseEstimator):
    """Generalised propensity score for a dose with a few distinct values.

    For tiers, or counts such as notifications per week: a classifier's
    predicted probability of each level. With a discrete dose, varpi/pi is a
    ratio of probabilities, which is the right weight (a continuous density is
    not). :func:`fit_dose_response` uses it automatically when the dose has at
    most ``max_levels`` distinct values.

    Parameters
    ----------
    classifier : sklearn classifier, optional
        Default stacks a spline logistic regression with boosting, which gives
        far better-calibrated probabilities for rare levels than boosting alone.
    defensive : float, default 0.05
        Share of the marginal level probabilities mixed into every prediction,
        ``p = (1 - defensive) * p(a | x) + defensive * p(a)``. This bounds each
        weight by ``1 / defensive`` (20 by default). Without it, rare top or
        bottom levels got near-zero probabilities and their weights blew the
        ends of the curve up in smaller samples.
    min_count : int, default 20
        Levels with fewer rows are merged into a neighbour.
    floor : float, default 1e-4
        Lower bound on the returned probabilities.
    n_jobs : int, optional
        Parallel jobs for the default classifier.
    random_state : int, default 0
        Seed for the default classifier.
    """

    def __init__(self, classifier=None, defensive=0.05, min_count=20, floor=1e-4, n_jobs=None, random_state=0):
        self.classifier = classifier
        self.min_count = min_count
        self.defensive = defensive
        self.floor = floor
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, A):
        """Fit the level classifier, merging levels with fewer than ``min_count`` rows.

        Parameters
        ----------
        X : array-like
            Confounders (numeric).
        A : array-like
            Dose.

        Returns
        -------
        DiscreteGPS
            self.
        """
        A = np.asarray(A, float)
        self.levels_ = np.unique(A)
        clf = self.classifier if self.classifier is not None else default_classifier(
            n_jobs=self.n_jobs, random_state=self.random_state)
        codes = np.searchsorted(self.levels_, A)
        raw = np.bincount(codes, minlength=len(self.levels_))
        # merge levels with fewer than min_count rows into a neighbour, so the classifier never
        # sees a near-empty class; probability is shared within a merged block by level frequency
        self.block_ = _merge_rare(raw, self.min_count)
        nb = self.block_.max() + 1
        self.clf_ = clone(clf).fit(X, self.block_[codes]) if nb > 1 else None
        counts = raw + 1.0                                                # add-one smoothing
        self.marginal_ = counts / counts.sum()
        block_tot = np.bincount(self.block_, weights=counts, minlength=nb)
        self.share_ = counts / block_tot[self.block_]                     # P(level | block)
        return self

    def density(self, X, a):
        """Probability of each row's dose level given X.

        Parameters
        ----------
        X : array-like
            Confounders (numeric).
        a : array-like
            Dose for each row, snapped to the nearest observed level.

        Returns
        -------
        ndarray
            p(a_i | x_i) for each row.
        """
        a = np.asarray(a, float)
        code = np.clip(np.searchsorted(self.levels_, a), 0, len(self.levels_) - 1)
        left = np.clip(code - 1, 0, None)
        code = np.where(np.abs(self.levels_[left] - a) < np.abs(self.levels_[code] - a), left, code)
        blk = self.block_[code]
        out = np.ones(len(a))
        if self.clf_ is not None:
            proba = self.clf_.predict_proba(X)
            out = np.zeros(len(a))
            for j, c in enumerate(self.clf_.classes_):
                hit = blk == c
                out[hit] = proba[hit, j]
        out = out * self.share_[code]
        out = (1 - self.defensive) * out + self.defensive * self.marginal_[code]
        return np.maximum(out, self.floor)


def _merge_rare(counts, min_count):
    """Block id per level: adjacent levels are merged until every block has >= min_count rows."""
    blocks = [[j] for j in range(len(counts))]
    tot = lambda b: sum(counts[j] for j in b)           # noqa: E731
    while len(blocks) > 1:
        small = [i for i, b in enumerate(blocks) if tot(b) < min_count]
        if not small:
            break
        i = min(small, key=lambda k: tot(blocks[k]))
        if i == 0:
            nbr = 1
        elif i == len(blocks) - 1:
            nbr = i - 1
        else:
            nbr = i - 1 if tot(blocks[i - 1]) <= tot(blocks[i + 1]) else i + 1
        lo, hi = sorted((i, nbr))
        blocks[lo:hi + 1] = [blocks[lo] + blocks[hi]]
    out = np.empty(len(counts), int)
    for k, b in enumerate(blocks):
        out[b] = k
    return out


@dataclass
class Nuisances:
    """Cross-fitted nuisance values, one per row.

    Attributes
    ----------
    mu : ndarray
        Outcome model E[Y | X, A] at the row's own dose.
    pi : ndarray
        Density (or probability) of the row's dose given X.
    varpi : ndarray
        Marginal density of the dose.
    m : ndarray
        mu averaged over X at the row's dose.
    a_grid : ndarray, optional
        Dose grid for the variance term.
    q : ndarray, optional
        Each row's outcome model on ``a_grid`` (see ``nuisance_var``).
    a_hat : ndarray, optional
        Out-of-fold predicted dose E[A | X] (location-scale dose models only).
    pit : ndarray, optional
        Out-of-fold CDF of each row's dose given X; uniform if the dose model
        is calibrated (location-scale dose models only).
    """
    mu: np.ndarray          # mu_hat(X_i, A_i)
    pi: np.ndarray          # pi_hat(A_i | X_i)
    varpi: np.ndarray       # varpi_hat_g(A_i)   (marginal density, within group g_i)
    m: np.ndarray           # m_hat_g(A_i) = mean_x mu_hat(x, A_i) over x in group g_i
    a_grid: np.ndarray = None   # evaluation grid for the nuisance-variance term
    q: np.ndarray = None        # (n, J): (mu_hat(X_i, t) - m_hat_g(t)) * varpi_hat_g(t) on a_grid; optional
    a_hat: np.ndarray = None    # out-of-fold E[A | X] from the dose model (GPS only)
    pit: np.ndarray = None      # out-of-fold F(A_i | X_i) from the dose model (GPS only)


def _feat(X, a):
    return np.column_stack([X, a])


def _folds(n, n_folds, fold_groups, random_state):
    """Fold labels. Rows sharing a fold_groups id (e.g. a customer, or a
    bootstrap duplicate of the same original row) always land in the same fold."""
    rng = np.random.default_rng(random_state)
    if fold_groups is None:
        return rng.permutation(np.arange(n) % n_folds)
    codes = pd.factorize(np.asarray(fold_groups))[0]
    u = rng.permutation(codes.max() + 1)
    return (u % n_folds)[codes]


def _predict_chunked(fn, Xr, ar, chunk=200_000):
    out = np.empty(len(ar))
    for s in range(0, len(ar), chunk):
        out[s:s + chunk] = fn(Xr[s:s + chunk], ar[s:s + chunk])
    return out


def cross_fit_nuisances(X, A, Y, outcome_model, gps, groups=None, n_folds=5,
                        n_grid=60, n_ref=1000, max_ref_total=60_000, max_levels=30,
                        fold_groups=None, n_jobs=None, nuisance_var=False, random_state=0) -> Nuisances:
    """Cross-fit the outcome model and the dose model.

    Returns everything :func:`pseudo_outcomes` needs. Either model may be None,
    in which case its outputs are NaN.

    Parameters
    ----------
    X : array-like
        Confounders, numeric. The group should also be (encoded) in X so the
        nuisance models can use it.
    A, Y : array-like
        Dose and outcome.
    outcome_model : sklearn regressor or None
        Model for E[Y | X, A].
    gps : GPS, DiscreteGPS, BalancingWeights or None
        The weight model.
    groups : array-like, optional
        Finest grouping level, one label per row. Integrals over P(x) are taken
        within each group, so regressing the pseudo-outcome on (A, group)
        targets theta_g(a) = E[Y(a) | G = g].
    n_folds : int, default 5
        Cross-fitting folds.
    n_grid : int, default 60
        Dose-grid points for the integrals.
    n_ref : int, default 1000
        Rows per group used for the integrals.
    max_ref_total : int, default 60000
        Rows in total used for the integrals.
    max_levels : int, default 30
        If A has at most this many distinct values it is treated as discrete,
        and integrals are evaluated at those values exactly.
    fold_groups : array-like, optional
        Ids kept together in cross-fitting (e.g. customer id).
    n_jobs : int, optional
        Folds fitted in parallel threads (None = 1, -1 = all cores).
    nuisance_var : bool, default False
        Also return ``q``, each row's outcome model on the dose grid (centred
        and weighted), used for the variance term that accounts for estimating
        m(a) (Kennedy et al. 2017).
    random_state : int, default 0
        Seed for the folds.

    Returns
    -------
    Nuisances
    """
    X = np.asarray(X, float)
    A = np.asarray(A, float)
    Y = np.asarray(Y, float)
    n = len(Y)
    g = np.zeros(n, int) if groups is None else pd.factorize(np.asarray(groups))[0]
    G = g.max() + 1
    rng = np.random.default_rng(random_state)

    levels = np.unique(A)
    if len(levels) <= max_levels:
        a_grid = levels                       # discrete dose: exact evaluation points
    else:
        a_grid = np.linspace(*np.quantile(A, [0.001, 0.999]), n_grid)
    J = len(a_grid)

    # reference rows per group for the integrals (subsample big groups, cap total)
    per_group = int(max(30, min(n_ref, max_ref_total // G)))
    ref_idx = [rng.permutation(np.flatnonzero(g == k))[:per_group] for k in range(G)]
    ref_all = np.concatenate(ref_idx)
    ref_grp = np.concatenate([np.full(len(r), k) for k, r in enumerate(ref_idx)])
    counts = np.bincount(ref_grp, minlength=G)
    Xr = np.repeat(X[ref_all], J, axis=0)
    ar = np.tile(a_grid, len(ref_all))
    gr = np.repeat(ref_grp, J)
    jr = np.tile(np.arange(J), len(ref_all))

    mu = np.full(n, np.nan)
    pi = np.full(n, np.nan)
    m_tab = np.zeros((G, J))
    w_tab = np.zeros((G, J))
    fold = _folds(n, n_folds, fold_groups, random_state)
    is_ratio = gps is not None and getattr(gps, "is_ratio", False)
    in_sample = gps is not None and getattr(gps, "in_sample", False)

    def fit_fold(k):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        out = {"te": te}
        if outcome_model is not None:
            om = clone(outcome_model).fit(_feat(X[tr], A[tr]), Y[tr])
            out["mu"] = om.predict(_feat(X[te], A[te]))
            out["m"] = _predict_chunked(lambda x, a: om.predict(_feat(x, a)), Xr, ar)
            if nuisance_var:
                Xg = np.repeat(X[te], J, axis=0)
                out["mu_grid"] = _predict_chunked(lambda x, a: om.predict(_feat(x, a)), Xg,
                                                  np.tile(a_grid, len(te))).reshape(len(te), J)
        if gps is None or in_sample:
            pass                 # in-sample weights (balancing) are computed once below
        elif is_ratio:
            # weight learned directly (automatic debiasing): no density needed
            gm = clone(gps).fit(X[tr], A[tr], None if groups is None else g[tr])
            out["ratio"] = gm.weight(X[te], A[te], None if groups is None else g[te])
        else:
            gm = clone(gps).fit(X[tr], A[tr])
            out["pi"] = gm.density(X[te], A[te])
            out["w"] = _predict_chunked(gm.density, Xr, ar)
            if hasattr(gm, "pit"):
                out["pit"] = gm.pit(X[te], A[te])
                out["a_hat"] = gm.mean_model_.predict(X[te])
        return out

    # folds run in threads: the heavy lifting (boosting, linear algebra) releases the GIL
    results = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(fit_fold)(k) for k in range(n_folds))
    ratio_w = np.full(n, np.nan)
    pit = np.full(n, np.nan) if any("pit" in r for r in results) else None
    a_hat = np.full(n, np.nan) if pit is not None else None
    mu_grid = np.full((n, J), np.nan) if nuisance_var else None
    for r in results:
        if "mu_grid" in r:
            mu_grid[r["te"]] = r["mu_grid"]
        te = r["te"]
        if "mu" in r:
            mu[te] = r["mu"]
            np.add.at(m_tab, (gr, jr), r["m"])
        if "pi" in r:
            pi[te] = r["pi"]
            np.add.at(w_tab, (gr, jr), r["w"])
        if "pit" in r:
            pit[te] = r["pit"]
            a_hat[te] = r["a_hat"]
        if "ratio" in r:
            pi[te] = 1.0
            ratio_w[te] = r["ratio"]
    m_tab /= (counts[:, None] * n_folds)
    w_tab /= (counts[:, None] * n_folds)

    m = np.empty(n)
    varpi = np.empty(n)
    for k in range(G):
        idx = g == k
        m[idx] = np.interp(A[idx], a_grid, m_tab[k])
        varpi[idx] = np.interp(A[idx], a_grid, w_tab[k])
    if gps is not None and getattr(gps, "in_sample", False):
        pi = np.ones(n)
        varpi = gps.fit_weights(X, A, None if groups is None else g, Y=Y)
    elif gps is not None and getattr(gps, "is_ratio", False):
        varpi = ratio_w          # pseudo-outcomes use varpi / pi = learned weight
    q = None
    if mu_grid is not None:
        wt = w_tab if not (gps is not None and (getattr(gps, "in_sample", False) or getattr(gps, "is_ratio", False))) \
            else np.ones((G, J)) / max(np.ptp(a_grid), 1e-12)          # no density: use a flat varpi
        q = (mu_grid - m_tab[g]) * wt[g]
    return Nuisances(mu=mu, pi=pi, varpi=varpi, m=m, a_grid=a_grid, q=q, a_hat=a_hat, pit=pit)


def capped_weights(nuis: Nuisances, max_weight_quantile=0.99):
    """The weights ``varpi / pi`` capped at a quantile, as the pseudo-outcomes use them.

    Returns
    -------
    w : ndarray
        Capped weights.
    capped : ndarray of bool
        Rows whose weight was capped.
    """
    w = nuis.varpi / nuis.pi
    if max_weight_quantile is None:
        return w, np.zeros(len(w), bool)
    cap = np.quantile(w, max_weight_quantile)
    return np.minimum(w, cap), w > cap


def pseudo_outcomes(nuis: Nuisances, Y, kind="dr", max_weight_quantile=0.99):
    """Pseudo-outcomes whose regression on A estimates the dose-response curve.

    Parameters
    ----------
    nuis : Nuisances
        Output of :func:`cross_fit_nuisances`.
    Y : array-like
        Outcome.
    kind : {"dr", "ipw", "plugin"}, default "dr"
        ``"dr"``: ``(Y - mu) * varpi / pi + m`` (Kennedy et al. 2017), right if
        either model is. ``"ipw"``: ``Y * varpi / pi``, needs the GPS right.
        ``"plugin"``: ``m``, needs the outcome model right.
    max_weight_quantile : float, default 0.99
        Cap the weights ``varpi / pi`` at this quantile.

    Returns
    -------
    ndarray
        One pseudo-outcome per row.
    """
    w, _ = capped_weights(nuis, max_weight_quantile)
    Y = np.asarray(Y, float)
    if kind == "dr":
        return (Y - nuis.mu) * w + nuis.m
    if kind == "ipw":
        return Y * w
    if kind == "plugin":
        return nuis.m.copy()
    raise ValueError(kind)
