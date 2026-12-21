"""Data-generating processes for the three simulations. Every DGP returns the
true dose-response function(s) so estimates can be scored against the truth."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


# --------------------------------------------------------------------------- 1
CURVES = {
    # rises then falls: e.g. discount depth vs margin, dose vs recovery
    "inverted_u": lambda a: 1.5 * a - 0.8 * a ** 2,
    # peak in the middle of the observed doses, so both sides of the hump show
    "inverted_u_centred": lambda a: 0.5 - 1.0 * a ** 2,
    # strong early effect that saturates: e.g. ad spend vs conversions
    "saturating": lambda a: 2.5 * (1 - np.exp(-1.5 * (a + 1.5))) - 2.0,
}


def sim_nonlinear(n=4000, curve="inverted_u", seed=0, shift=0.0):
    """Sim 1. Confounded continuous treatment with a nonlinear effect."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    m = 0.6 * X[:, 0] + 0.4 * np.tanh(2 * X[:, 1]) + 0.25 * X[:, 2] ** 2 - 0.25
    s = 0.45 + 0.35 * _sigmoid(X[:, 3])
    A = m + shift + s * rng.normal(size=n)
    f = CURVES[curve]
    Y = f(A) + 1.0 * X[:, 0] + 0.8 * np.sin(2 * X[:, 1]) + 0.5 * X[:, 2] ** 2 + rng.normal(size=n)
    return X, A, Y, f


# --------------------------------------------------------------------------- 2
def sim_double_robust(n=3000, effect="inverted_u", seed=0):
    """Sim 2. Strongly nonlinear confounding, so a linear nuisance model is
    badly misspecified while a boosted model is (approximately) correct."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, 4))
    m = 0.5 * (0.9 * np.sin(1.5 * X[:, 0]) + 0.35 * X[:, 1] ** 2 - 0.4 + 0.3 * (X[:, 2] > 0))
    s = 0.8 + 0.3 * _sigmoid(2 * X[:, 0])   # enough noise for good overlap
    A = m + s * rng.normal(size=n)
    f = (lambda a: 1.0 * a) if effect == "linear" else CURVES["inverted_u"]
    g = 2.0 * np.sin(1.5 * X[:, 0]) + 0.8 * X[:, 1] ** 2 + 0.5 * X[:, 3]
    Y = f(A) + g + 0.7 * rng.normal(size=n)
    return X, A, Y, f


# --------------------------------------------------------------------------- 3
def _random_shape(rng, sd_lin, sd_quad, sd_sin):
    c1, c2, c3 = rng.normal(0, sd_lin), rng.normal(0, sd_quad), rng.normal(0, sd_sin)
    ph = rng.uniform(0, 2 * np.pi)
    return lambda a: c1 * a + c2 * (a ** 2 - 0.6) + c3 * np.sin(2.0 * a + ph)


def sim_hierarchical(n_regions=8, stores_per_region=25, median_store_n=60, seed=0):
    """Sim 3. Region > store hierarchy. Each store has its own curve
    = global + region deviation + store deviation. Store sizes are heavy-tailed,
    so many stores have only a handful of observations."""
    rng = np.random.default_rng(seed)
    f0 = CURVES["inverted_u"]
    region_dev = [_random_shape(rng, 0.45, 0.30, 0.20) for _ in range(n_regions)]
    rows, truth = [], {}
    for r in range(n_regions):
        for j in range(stores_per_region):
            sid = f"r{r}_s{j:02d}"
            n_s = int(np.clip(np.exp(rng.normal(np.log(median_store_n), 0.9)), 8, 800))
            store_dev = _random_shape(rng, 0.25, 0.15, 0.10)
            alpha = rng.normal(0, 1.0)        # store baseline   -> affects Y
            delta = rng.normal(0, 0.25)       # store policy     -> affects A (confounding)
            X = rng.normal(size=(n_s, 3))
            m = 0.5 + delta + 0.6 * X[:, 0] + 0.3 * np.tanh(2 * X[:, 1]) + 0.4 * alpha * 0.5
            A = m + (0.45 + 0.2 * _sigmoid(X[:, 2])) * rng.normal(size=n_s)
            fs = (lambda a, rd=region_dev[r], sd=store_dev: f0(a) + rd(a) + sd(a))
            Y = fs(A) + alpha + 1.0 * X[:, 0] + 0.6 * np.sin(2 * X[:, 1]) + rng.normal(size=n_s)
            truth[(f"r{r}", sid)] = fs
            rows.append(pd.DataFrame({"region": f"r{r}", "store": sid, "x0": X[:, 0],
                                      "x1": X[:, 1], "x2": X[:, 2], "A": A, "Y": Y}))
    df = pd.concat(rows, ignore_index=True)
    return df, truth, f0


# --------------------------------------------------------------------------- 5
def sim_high_dim(n=3000, p=50, seed=0, weak_share=0.6, return_oracle=False, effect="inverted_u"):
    """Sim 2's design plus many weak confounders.

    Four strong nonlinear confounders as in sim_double_robust, plus p - 4 weak
    ones (correlated, dense, small linear effects) that push both the dose and
    the outcome the same way. The total size of the weak confounding is fixed
    as p grows, so a larger p spreads the same confounding over more variables,
    which is harder for a regularised model to learn.
    """
    rng = np.random.default_rng(seed)
    rho = 0.3
    Z = rng.normal(size=(n, p))
    X = np.sqrt(1 - rho) * Z + np.sqrt(rho) * rng.normal(size=(n, 1))  # equicorrelated
    X[:, :4] = 2 * (_sigmoid(1.7 * X[:, :4]) - 0.5) * 2                 # strong ones on ~(-2, 2)
    k = p - 4
    if k > 0:
        beta = np.random.default_rng(1234).choice([-1.0, 1.0], k) * np.random.default_rng(99).uniform(0.5, 1.5, k)
        weak = X[:, 4:] @ beta
        weak = weak_share * (weak - weak.mean()) / weak.std()
    else:
        weak = np.zeros(n)
    m = 0.5 * (0.9 * np.sin(1.5 * X[:, 0]) + 0.35 * X[:, 1] ** 2 - 0.4 + 0.3 * (X[:, 2] > 0)) + weak
    s = 0.8 + 0.3 * _sigmoid(2 * X[:, 0])
    A = m + s * rng.normal(size=n)
    f = (lambda a: 1.0 * a) if effect == "linear" else CURVES[effect]
    g = 2.0 * np.sin(1.5 * X[:, 0]) + 0.8 * X[:, 1] ** 2 + 0.5 * X[:, 3] + 2.5 * weak
    Y = f(A) + g + 0.7 * rng.normal(size=n)
    if return_oracle:   # true weight varpi(A)/pi(A|X), for benchmarking only
        from scipy.stats import norm
        pi = norm.pdf(A, m, s)
        varpi = np.array([norm.pdf(a, m, s).mean() for a in A])
        return X, A, Y, f, varpi / pi
    return X, A, Y, f


# --------------------------------------------------------------------------- DiD
def sim_did(n=3000, seed=0, curve="inverted_u_centred", mechanism="trait"):
    """Panel with a continuous dose; the dose acts only at t = 1.

    mechanism="trait": units carry an unobserved, time-invariant trait that raises both their dose
        and their outcome level; observed X drives the dose and the outcome trend. DiD is right.
    mechanism="past_outcome": outcomes are persistent (Y_t = 0.6 Y_{t-1} + ...), and the dose is set
        in response to the last pre-period outcome. Adjusting for the lagged outcome is right;
        DiD is biased (regression to the mean).
    Returns X, A, {t: Y_t for t in (-1, 0, 1)}, f."""
    rng = np.random.default_rng(seed)
    f = CURVES[curve]
    X = rng.normal(size=(n, 5))
    if mechanism == "past_outcome":
        g = 1.0 * X[:, 0] + 0.5 * X[:, 2] ** 2
        Y = {-2: g + rng.normal(size=n)}
        for t in (-1, 0):
            Y[t] = 0.6 * Y[t - 1] + g + 0.8 * rng.normal(size=n)
        A = 0.4 * (Y[0] - Y[0].mean()) / Y[0].std() + 0.4 * X[:, 0] + 0.3 * np.sin(2 * X[:, 1]) + 0.6 * rng.normal(size=n)
        Y[1] = 0.6 * Y[0] + g + f(A) + 0.8 * rng.normal(size=n)
        del Y[-2]
        return X, A, Y, f
    if mechanism != "trait":
        raise ValueError('mechanism must be "trait" or "past_outcome"')
    alpha = rng.normal(size=n)                                          # unobserved
    A = 0.5 * alpha + 0.4 * X[:, 0] + 0.3 * np.sin(2 * X[:, 1]) + 0.6 * rng.normal(size=n)
    g = 1.0 * X[:, 0] + 0.5 * X[:, 2] ** 2                              # level
    h = 0.6 * X[:, 1] + 0.3 * X[:, 0]                                   # trend, depends on X only
    Y = {t: 1.5 * alpha + g + t * h + (t == 1) * f(A) + 0.7 * rng.normal(size=n) for t in (-1, 0, 1)}
    return X, A, Y, f


# --------------------------------------------------------------------------- IV
def sim_iv(n=4000, seed=0, curve="inverted_u_centred", strength=0.6, confounding=1.0, direct=0.0):
    """Continuous dose with an unmeasured confounder and an instrument.

    An unobserved U raises the dose and lowers the outcome (e.g. case complexity raising
    wait time and lowering satisfaction), so adjusting for X alone is biased. The
    instrument Z (e.g. an unplanned staffing shortfall) shifts the dose by ``strength``
    per unit and, unless ``direct`` is non-zero, has no other path to the outcome.
    The first stage is A = m(X) + strength * Z + s(X) * eta with a single
    unobservable eta that carries U, as the control function assumes.

    Returns X, Z, A, Y, f (the true curve).
    """
    rng = np.random.default_rng(seed)
    f = curve if callable(curve) else CURVES[curve]
    X = rng.normal(size=(n, 4))
    Z = rng.normal(size=n)
    U = rng.normal(size=n)                                             # unobserved
    eta = 0.8 * U + 0.6 * rng.normal(size=n)                           # first-stage unobservable
    s = 0.45 + 0.2 * _sigmoid(X[:, 3])
    A = 0.4 * X[:, 0] + 0.3 * np.sin(2 * X[:, 1]) + strength * Z + s * eta
    Y = (f(A) + 0.8 * X[:, 0] + 0.5 * X[:, 2] ** 2 - confounding * U + direct * Z
         + 0.7 * rng.normal(size=n))
    return X, Z, A, Y, f


# ----------------------------------------------------------------------- binary
def sim_binary(n=3000, seed=0, base=0.6):
    """Confounded continuous dose with a 0/1 outcome (e.g. "satisfied" against wait time).

    P(Y = 1 | X, A) = sigmoid(base - 1.2 * softplus(A) + X effects); X raises the dose and lowers
    the outcome. The true curve is P(Y(a) = 1), the probability averaged over the population's X.

    Returns X, A, Y, f (the true curve, vectorised over a).
    """
    rng = np.random.default_rng(seed)

    def logit(a, X):
        return base - 1.2 * np.log1p(np.exp(2.0 * a)) / 2.0 - 0.8 * X[:, 0] + 0.5 * np.sin(2 * X[:, 1])
    X = rng.normal(size=(n, 4))
    A = 0.6 * X[:, 0] + 0.4 * np.tanh(2 * X[:, 1]) + (0.45 + 0.3 * _sigmoid(X[:, 3])) * rng.normal(size=n)
    Y = (rng.random(n) < _sigmoid(logit(A, X))).astype(float)
    Xr = np.random.default_rng(12345).normal(size=(20000, 4))           # population for the truth

    def f(a):
        a = np.atleast_1d(np.asarray(a, float))
        return np.array([_sigmoid(logit(np.full(len(Xr), v), Xr)).mean() for v in a])
    return X, A, Y, f
