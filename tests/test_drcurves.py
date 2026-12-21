import warnings
import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from drcurves import GPS, HierarchicalDoseResponse, fit_dose_response, prepare_X


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    A = 0.5 * X[:, 0] + rng.normal(size=n)
    Y = 1.5 * A - 0.8 * A ** 2 + X[:, 0] + rng.normal(size=n)
    return X, A, Y


def test_gps_density_integrates_to_one():
    X, A, _ = _data()
    gps = GPS(mean_model=LinearRegression(), heteroscedastic=False).fit(X, A)
    grid = np.linspace(-8, 8, 4001)
    dens = gps.density(np.repeat(X[:1], len(grid), 0), grid)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz   # np.trapezoid is numpy >= 2.0
    assert abs(trapezoid(dens, grid) - 1) < 0.05


def test_dr_curve_recovers_quadratic():
    X, A, Y = _data()
    om = make_pipeline(PolynomialFeatures(2), LinearRegression())
    gps = GPS(mean_model=LinearRegression(), heteroscedastic=False, residual="gaussian")
    m = fit_dose_response(X, A, Y, outcome_model=om, gps=gps)
    g = np.linspace(-1.5, 1.5, 30)
    est, _ = m.curve(g)
    truth = 1.5 * g - 0.8 * g ** 2
    assert np.sqrt(np.mean(((est - est.mean()) - (truth - truth.mean())) ** 2)) < 0.25


def test_partial_pooling_shrinks_small_groups():
    rng = np.random.default_rng(1)
    rows = []
    for gi in range(20):
        n = 400 if gi < 2 else 10
        a = rng.normal(size=n)
        rows.append(pd.DataFrame({"g": f"g{gi}", "a": a, "y": np.sin(a) + rng.normal(size=n)}))
    df = pd.concat(rows, ignore_index=True)
    grid = np.linspace(-1.5, 1.5, 20)
    err = {}
    for pooling in ["none", "partial"]:
        m = HierarchicalDoseResponse(pooling=pooling).fit(df.a, df.y, df[["g"]])
        e = [m.curve(grid, (f"g{gi}",))[0] for gi in range(2, 20)]
        err[pooling] = np.mean([np.sqrt(np.mean((c - np.sin(grid)) ** 2)) for c in e])
    assert err["partial"] < err["none"]


def test_unknown_group_falls_back_to_parent():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"r": rng.choice(["a", "b"], 500), "s": rng.choice(["x", "y"], 500),
                       "a": rng.normal(size=500)})
    df["y"] = df.a + rng.normal(size=500)
    m = HierarchicalDoseResponse().fit(df.a, df.y, df[["r", "s"]])
    g = np.linspace(-1, 1, 5)
    assert np.allclose(m.curve(g, ("a", "never_seen"))[0], m.curve(g, ("a",))[0])


# ---------------------------------------------------------------- uncertainty
def _single_fit(seed=0):
    X, A, Y = _data(seed=seed)
    om = make_pipeline(PolynomialFeatures(2), LinearRegression())
    gps = GPS(mean_model=LinearRegression(), heteroscedastic=False, residual="gaussian")
    return fit_dose_response(X, A, Y, outcome_model=om, gps=gps)


def test_simultaneous_band_is_wider_than_pointwise():
    m = _single_fit()
    g = np.linspace(-1.5, 1.5, 40)
    _, lo_p, hi_p, z_p = m.band(g, simultaneous=False)
    _, lo_s, hi_s, z_s = m.band(g, simultaneous=True)
    assert z_s > z_p and np.all(hi_s - lo_s >= hi_p - lo_p)


def test_contrast_and_optimal_dose():
    m = _single_fit()
    est, se = m.contrast(0.0, 1.0)
    assert abs(est - 0.7) < 3 * se + 0.05          # truth: 1.5 - 0.8
    opt = m.optimal_dose(np.linspace(-1.5, 1.5, 61))
    assert opt["lo"] <= 0.9375 <= opt["hi"]         # truth: 1.5 / 1.6
    assert opt["at_edge"] < 0.05


def test_cov_types_and_cluster_run():
    rng = np.random.default_rng(3)
    a = rng.normal(size=600)
    y = np.sin(a) + rng.normal(size=600)
    cl = np.repeat(np.arange(60), 10)
    m = HierarchicalDoseResponse().fit(a, y, cluster=cl)
    for ct in ["sandwich", "bayes", "robust_bayes"]:
        _, se = m.curve(np.linspace(-1, 1, 5), cov_type=ct)
        assert np.all(se > 0)


def test_flat_groups_without_hierarchy():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"store": rng.choice([f"s{i}" for i in range(15)], 1500),
                       "a": rng.normal(size=1500)})
    df["y"] = np.sin(df.a) + rng.normal(size=1500)
    m = HierarchicalDoseResponse().fit(df.a, df.y, df[["store"]])
    est, se = m.curve(np.linspace(-1, 1, 5), ("s3",))
    assert np.all(np.isfinite(est)) and np.all(se > 0)
    assert np.allclose(m.curve([0.0], ("unseen",))[0], m.curve([0.0])[0])


def test_bootstrap_runs():
    from drcurves import bootstrap_curves
    X, A, Y = _data(n=800)
    gps = GPS(mean_model=LinearRegression(), heteroscedastic=False, residual="gaussian")
    g = np.linspace(-1, 1, 10)
    out = bootstrap_curves(X, A, Y, LinearRegression(), gps, g, n_boot=4, n_folds=2)
    assert out[None]["draws"].shape == (4, 10) and np.all(out[None]["lo"] <= out[None]["hi"])


# ---------------------------------------------------------------- real-data robustness
def test_discrete_dose_uses_discrete_gps_and_recovers_curve():
    rng = np.random.default_rng(5)
    n = 1500          # small enough that the top and bottom levels are rare (regression test)
    X = rng.normal(size=(n, 2))
    # notifications per week, 0..8, more for engaged users (confounded)
    A = np.clip(np.round(3 + 1.2 * X[:, 0] + rng.normal(size=n) * 1.5), 0, 8)
    f = lambda a: 1.2 * a - 0.15 * a ** 2                      # noqa: E731  (peak at 4)
    Y = f(A) + 1.5 * X[:, 0] + rng.normal(size=n)
    om = make_pipeline(PolynomialFeatures(2), LinearRegression())
    m = fit_dose_response(X, A, Y, outcome_model=om)
    assert isinstance(m.nuisances_, object)
    g = np.arange(1, 8, dtype=float)
    est, _ = m.curve(g)
    t = f(g)
    assert np.sqrt(np.mean(((est - est.mean()) - (t - t.mean())) ** 2)) < 0.3
    opt = m.optimal_dose(np.linspace(1, 7, 61))
    assert opt["lo"] <= 4.0 <= opt["hi"]


def test_dataframe_inputs_series_groups_and_odd_names():
    rng = np.random.default_rng(6)
    n = 1500
    df = pd.DataFrame({"x": rng.normal(size=n), "segment": rng.choice(["a", "b", "c"], n),
                       "store": rng.choice(["north/1", "north/2", "south/1"], n)})
    df["A"] = 0.4 * df.x + rng.normal(size=n)
    df["Y"] = np.sin(df.A) + df.x + rng.normal(size=n)
    m = fit_dose_response(df[["x", "segment"]], df.A, df.Y,
                          outcome_model=make_pipeline(PolynomialFeatures(2), LinearRegression()),
                          gps=GPS(mean_model=LinearRegression(), heteroscedastic=False),
                          groups=df["store"], fold_groups=rng.integers(0, 300, n))
    e1, _ = m.curve([0.0], ("north/1",))
    e2, _ = m.curve([0.0], ("north/2",))
    assert np.isfinite(e1).all() and np.isfinite(e2).all()
    d = m.diagnostics()
    assert d["groups"]["n_groups"] == 3 and 0 < d["weights"]["ess_share"] <= 1


def test_nan_outcome_raises():
    import pytest
    X, A, Y = _data(n=300)
    Y[3] = np.nan
    with pytest.raises(ValueError):
        fit_dose_response(X, A, Y, outcome_model=LinearRegression())


def test_many_groups_sparse_path():
    rng = np.random.default_rng(7)
    S = 400
    st = rng.integers(0, S, S * 12)
    a = rng.normal(size=len(st))
    y = np.sin(a) + rng.normal(size=len(st))
    m = HierarchicalDoseResponse().fit(a, y, pd.DataFrame({"r": st % 15, "s": st}))
    assert m.p_ > m.dense_max
    est, se = m.curve(np.linspace(-1, 1, 5), (3, 18))
    assert np.all(np.isfinite(est)) and np.all(se > 0)


@pytest.mark.slow
def test_riesz_weights_track_true_ratio_and_default():
    from scipy.stats import norm
    from drcurves.riesz import RieszWeights
    rng = np.random.default_rng(8)
    n = 4000
    X = rng.normal(size=(n, 3))
    m = 0.8 * X[:, 0] + 0.5 * np.sin(2 * X[:, 1])
    A = m + rng.normal(size=n)
    true = np.array([norm.pdf(a, m, 1).mean() for a in A[:500]]) / norm.pdf(A[:500], m[:500], 1)
    w = RieszWeights().fit(X[500:], A[500:]).weight(X[:500], A[:500])
    assert np.corrcoef(np.log(w + 1e-3), np.log(true))[0, 1] > 0.6
    # learned weights plug into the pipeline in place of a GPS
    Y = 1.5 * A - 0.8 * A ** 2 + X[:, 0] + rng.normal(size=n)
    mdl = fit_dose_response(X, A, Y, outcome_model=make_pipeline(PolynomialFeatures(2), LinearRegression()),
                            gps=RieszWeights())
    assert np.allclose(mdl.nuisances_.pi, 1.0)
    g = np.linspace(-1.5, 1.5, 30)
    est, _ = mdl.curve(g)
    t = 1.5 * g - 0.8 * g ** 2
    assert np.sqrt(np.mean(((est - est.mean()) - (t - t.mean())) ** 2)) < 0.25


def test_balancing_weights_decorrelate_dose():
    from drcurves import BalancingWeights
    rng = np.random.default_rng(9)
    n = 2000
    X = rng.normal(size=(n, 5))
    A = X[:, 0] + 0.5 * X[:, 1] ** 2 + rng.normal(size=n)
    w = BalancingWeights().fit_weights(X, A)
    a = A - np.average(A, weights=w)
    for j in range(5):
        x = X[:, j] - np.average(X[:, j], weights=w)
        raw = abs(np.corrcoef(A, X[:, j])[0, 1])
        bal = abs(np.average(a * x, weights=w)) / np.sqrt(np.average(a ** 2, weights=w) * np.average(x ** 2, weights=w))
        assert bal < 0.05 and bal <= raw + 1e-9


def test_coverage_check_runs():
    from drcurves import BalancingWeights, coverage_check
    rng = np.random.default_rng(10)
    n = 800
    X = rng.normal(size=(n, 3))
    A = 0.6 * X[:, 0] + rng.normal(size=n)
    Y = np.sin(A) + X[:, 0] + rng.normal(size=n)
    gps = lambda r: GPS(mean_model=LinearRegression(), heteroscedastic=False, residual="gaussian")  # noqa: E731
    summary, per = coverage_check(X, A, Y, outcome_model=LinearRegression(), n_reps=2, n_folds=2,
                                  weights={"density": gps, "balancing": lambda r: BalancingWeights()},
                                  verbose=False)
    assert set(summary.weights) == {"density", "balancing"}
    assert summary.pointwise.between(0, 1).all() and len(per) == 4
    assert (summary.critical_simultaneous >= summary.critical_pointwise).all()


def test_default_models_recover_curve_with_nan_in_x():
    """End-to-end regression test of the defaults: stacked models, density weights, one curve."""
    from drcurves.simulate import sim_nonlinear
    X, A, Y, f = sim_nonlinear(n=2000, curve="inverted_u_centred", seed=11)
    X = np.asarray(X, float).copy()
    X[::50, 2] = np.nan                       # missing values are handled by the default models
    m = fit_dose_response(X, A, Y)
    g = np.linspace(*np.quantile(A, [0.05, 0.95]), 30)
    est, se = m.curve(g, centre=True)
    t = f(g) - f(g).mean()
    assert np.sqrt(np.mean((est - t) ** 2)) < 0.2
    assert np.all(se > 0)


def test_input_checks():
    rng = np.random.default_rng(12)
    X, A, Y = rng.normal(size=(300, 2)), rng.normal(size=300), rng.normal(size=300)
    om = LinearRegression()
    gps = GPS(mean_model=LinearRegression(), heteroscedastic=False)
    with pytest.raises(ValueError, match="same length"):
        fit_dose_response(X, A[:-1], Y, outcome_model=om, gps=gps)
    with pytest.raises(ValueError, match="constant"):
        fit_dose_response(X, np.ones(300), Y, outcome_model=om, gps=gps)
    with pytest.raises(ValueError, match="finite"):
        fit_dose_response(X, np.r_[np.nan, A[1:]], Y, outcome_model=om, gps=gps)
    groups = pd.Series(rng.choice(list("abcdefghijklmnopqrstuvwxyz") * 2, 300))
    groups.iloc[:3] = ["tiny1", "tiny2", "tiny3"]
    with pytest.warns(UserWarning, match="fewer than"):
        fit_dose_response(X, A, Y, outcome_model=om, gps=gps, groups=groups)


def test_merge_rare_levels():
    from drcurves.nuisance import _merge_rare
    assert list(_merge_rare(np.array([1, 30, 40, 5, 2]), 20)) == [0, 0, 1, 1, 1]
    assert list(_merge_rare(np.array([50, 60]), 20)) == [0, 1]


def test_did_design_removes_stable_trait_and_placebo_is_small():
    from drcurves import placebo_check
    from drcurves.simulate import sim_did
    X, A, Y, f = sim_did(n=1500, seed=3)
    g = np.linspace(*np.quantile(A, [0.05, 0.95]), 30)
    t = f(g) - f(g).mean()
    rmse = lambda m: np.sqrt(np.mean((m.curve(g, centre=True)[0] - t) ** 2))   # noqa: E731
    levels = fit_dose_response(X, A, Y[1])
    did = fit_dose_response(X, A, Y[1], y_pre=Y[0])
    assert did.design_ == "did" and rmse(did) < 0.25 < rmse(levels)
    pc = placebo_check(X, A, Y[0], Y[-1], main=did)
    assert pc["relative"] < 0.15
    with pytest.raises(ValueError, match="needs y_pre"):
        fit_dose_response(X, A, Y[1], design="did")


def test_plot_returns_axes():
    import matplotlib
    matplotlib.use("Agg")
    rng = np.random.default_rng(13)
    a = rng.normal(size=600)
    y = np.sin(a) + rng.normal(size=600)
    g = pd.DataFrame({"r": rng.choice(["n", "s"], 600)})
    m = HierarchicalDoseResponse().fit(a, y, g)
    ax = m.plot(paths=[None, ("n",), ("s",)], truth=np.sin, band="simultaneous")
    assert len(ax.lines) >= 4


def test_unseen_group_band_is_wider_than_parent():
    rng = np.random.default_rng(14)
    n = 3000
    reg = rng.choice(["n", "s"], n)
    sto = np.char.add(reg, rng.integers(0, 20, n).astype(str))
    a = rng.normal(size=n)
    dev = {s: rng.normal(scale=0.4) for s in np.unique(sto)}
    y = np.sin(a) + np.array([dev[s] for s in sto]) * a + rng.normal(size=n)
    m = HierarchicalDoseResponse().fit(a, y, pd.DataFrame({"r": reg, "s": sto}))
    g = np.linspace(-1.5, 1.5, 20)
    e_r, s_r = m.curve(g, ("n",), centre=True)
    e_new, s_new = m.curve(g, ("n", "brand_new"), centre=True)
    assert np.allclose(e_r, e_new) and np.all(s_new >= s_r) and s_new.mean() > 1.3 * s_r.mean()
    _, s_old = m.curve(g, ("n", "brand_new"), centre=True, predictive=False)
    assert np.allclose(s_old, s_r)


def test_nuisance_variance_term_and_past_outcome_sim():
    from drcurves.simulate import sim_did
    rng = np.random.default_rng(15)
    n = 1200
    X = rng.normal(size=(n, 2))
    A = 0.5 * X[:, 0] + rng.normal(size=n)
    Y = np.sin(A) + X[:, 1] * A + rng.normal(size=n)       # confounder interacts with the dose
    m = fit_dose_response(X, A, Y, outcome_model=make_pipeline(PolynomialFeatures(2), LinearRegression()),
                          gps=GPS(mean_model=LinearRegression(), heteroscedastic=False))
    assert m.nuisances_.q.shape[0] == n and m._nmeat is not None
    g = np.linspace(-1, 1, 10)
    _, s_with = m.curve(g)
    m._nmeat, m._cov_cache = None, {}
    _, s_without = m.curve(g)
    assert np.all(s_with >= s_without - 1e-12)
    Xp, Ap, Yp, _ = sim_did(n=300, seed=1, mechanism="past_outcome")
    assert set(Yp) == {-1, 0, 1} and len(Ap) == 300


def test_iv_design_removes_unmeasured_confounding():
    from drcurves import iv_checks
    from drcurves.simulate import sim_iv
    X, Z, A, Y, f = sim_iv(n=2000, seed=2)
    g = np.linspace(*np.quantile(A, [0.05, 0.95]), 30)
    t = f(g) - f(g).mean()
    rmse = lambda m: np.sqrt(np.mean((m.curve(g, centre=True)[0] - t) ** 2))   # noqa: E731
    naive = fit_dose_response(X, A, Y)
    iv = fit_dose_response(X, A, Y, z=Z)
    assert iv.design_ == "iv" and rmse(iv) < 0.15 < 0.4 < rmse(naive)
    fs = iv.diagnostics()["first_stage"]
    assert fs["partial_r2"] > 0.3 and fs["f_stat"] > 100
    rng = np.random.default_rng(0)
    c = iv_checks(X, Z, A, Y=Y, placebos={"null": rng.normal(size=2000), "leaky": 0.3 * Z + rng.normal(size=2000)},
                  subset=X[:, 3] > 0)
    assert c["first_stage"]["p_value"] < 1e-6
    assert c["placebos"]["null"]["p_value"] > 0.01 and c["placebos"]["leaky"]["p_value"] < 1e-6
    assert c["subset_first_stage"]["p_value"] < 1e-6             # z still moves the dose there
    with pytest.raises(ValueError, match="placebo"):
        iv_checks(X, Z, A, placebos={"short": np.zeros(10)})
    with pytest.raises(ValueError, match="sensitivity bounds are not defined"):
        iv.sensitivity()


def test_iv_input_checks_and_weak_warning():
    from drcurves.simulate import sim_iv
    X, Z, A, Y, _ = sim_iv(n=600, seed=4, strength=0.0)
    with pytest.raises(ValueError, match="needs z"):
        fit_dose_response(X, A, Y, design="iv")
    with pytest.raises(ValueError, match='design="iv"'):
        fit_dose_response(X, A, Y, z=Z, design="did")
    with pytest.raises(ValueError, match="cannot be combined"):
        fit_dose_response(X, A, Y, z=Z, y_pre=Y)
    with pytest.raises(ValueError, match="constant"):
        fit_dose_response(X, A, Y, z=np.ones(600))
    with pytest.warns(UserWarning, match="Weak instrument"):
        fit_dose_response(X, A, Y, z=Z)
    with pytest.raises(ValueError, match="continuous dose"):
        fit_dose_response(X, np.round(A), Y, z=Z)
    with pytest.raises(TypeError, match="GPS"):
        fit_dose_response(X, A, Y, z=Z, first_stage=object())



def test_half_sampling_bootstrap_and_iv():
    from drcurves import bootstrap_curves
    from drcurves.bootstrap import _resample
    from drcurves.simulate import sim_iv
    idx = _resample(1000, None, True, np.random.default_rng(0), half=True)
    assert len(idx) == 500 and len(np.unique(idx)) == 500
    X, Z, A, Y, _ = sim_iv(n=500, seed=5)
    g = np.linspace(-1, 1, 5)
    b = bootstrap_curves(X, A, Y, None, None, g, z=Z, n_boot=2, centre=True)[None]
    assert b["draws"].shape == (2, 5) and np.all(b["lo"] <= b["hi"])
    with pytest.raises(ValueError, match="refit_nuisances"):
        bootstrap_curves(X, A, Y, None, None, g, z=Z, n_boot=1, refit_nuisances=False)
    with pytest.raises(ValueError, match="scheme"):
        bootstrap_curves(X, A, Y, None, None, g, n_boot=1, scheme="jackknife")


def test_group_support_safeguard():
    from drcurves.simulate import sim_hierarchical
    df, _, _ = sim_hierarchical(n_regions=3, stores_per_region=6, seed=1)
    m = fit_dose_response(df[["x0", "x1", "x2"]], df.A, df.Y, groups=df[["region", "store"]])
    sup = m.supports()
    p = tuple(sup.sort_values("share_of_range").path.iloc[0])
    lo, hi = m.support(p)
    glo, ghi = m.support()
    assert glo < lo < hi < ghi
    g = np.linspace(glo, ghi, 30)
    with pytest.warns(UserWarning, match="outside the doses"):
        m.curve(g, p)
    assert np.all((m.grid(p) >= lo) & (m.grid(p) <= hi))
    m.outside_support = "mask"
    est, se = m.curve(g, p, centre=True)
    inside = (g >= lo) & (g <= hi)
    assert np.isnan(est[~inside]).all() and np.isfinite(est[inside]).all()
    assert np.isnan(m.contrast(glo, ghi, p)[0])
    opt = m.optimal_dose(g, p)
    assert lo <= opt["dose"] <= hi and lo <= opt["support"][0]
    assert m.support((p[0], "brand-new-store")) == m.support((p[0],))       # unseen: parent's range
    _, blo, bhi, _ = m.band(g, p, centre=True)
    assert np.isnan(blo[~inside]).all() and np.isfinite(bhi[inside]).all()
    assert np.isnan(m.draws(g, p, n_draws=5)[:, ~inside]).all()
    m.outside_support = "ignore"
    assert np.isfinite(m.curve(g, p)[0]).all()
    opt = m.optimal_dose(g, p, within_support=True)                          # restricts under "ignore" too
    assert lo <= opt["support"][0] and opt["support"][1] <= hi
    assert m.optimal_dose(g, p, within_support=False)["support"] == (g.min(), g.max())
    import matplotlib
    matplotlib.use("Agg")
    m.outside_support = "warn"
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                       # plot marks, never warns
        m.plot(g, paths=[p, None])
    assert m.outside_support == "warn"


def test_diagnostics_and_report():
    from drcurves.simulate import sim_nonlinear
    X, A, Y, _ = sim_nonlinear(n=1500, curve="inverted_u_centred", seed=2)
    m = fit_dose_response(X, A, Y)
    bal = m.balance()
    x0 = bal[bal.feature == "x0"].iloc[0]
    assert abs(x0.before) > 0.5 and abs(x0.after) < abs(x0.before)
    ob = m.overlap_by_dose(n_bins=5)
    assert len(ob) == 5 and ob.ess_share.between(0, 1).all()
    fit = m.nuisance_fit()
    assert fit["outcome_r2"] > 0.5 and fit["pit_ks"] < 0.06
    rep = m.report(verbose=False)
    assert {"Balance after weighting", "Dose model calibration"} <= set(rep.check)
    cm = m.confounder_map()
    assert cm[cm.feature == "x0"].role.iloc[0] == "confounder"
    import matplotlib
    matplotlib.use("Agg")
    from drcurves import plot_balance, plot_confounder_map
    plot_balance(bal)
    plot_confounder_map(cm)


def test_balance_ignores_noise_categories_and_benchmark_handles_them():
    from drcurves.simulate import sim_nonlinear
    X, A, Y, _ = sim_nonlinear(n=1200, curve="inverted_u_centred", seed=3)
    rng = np.random.default_rng(1)
    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(5)])
    df["shop"] = rng.integers(0, 300, 1200).astype(str)                      # noise, 300 levels
    m = fit_dose_response(df, A, Y)
    shop = m.balance().set_index("feature").loc["shop"]
    assert shop.kind == "categorical" and shop.before < 0.15 and shop.after < 0.15
    b = m.benchmark(["shop"])
    assert b.r2_y.iloc[0] < 0.05


def test_sensitivity_covers_hidden_confounding():
    from drcurves.simulate import _sigmoid, sim_iv
    X, Z, A, Y, f = sim_iv(n=2000, seed=1)
    s = 0.45 + 0.2 * _sigmoid(X[:, 3])
    r2_a = np.mean(0.64 * s ** 2) / np.mean(0.36 + s ** 2)              # oracle strengths of U
    vu = 1 - 0.64 * s ** 2 / (0.36 + s ** 2)
    r2_y = np.mean(vu) / (np.mean(vu) + 0.49)
    m = fit_dose_response(X, A, Y)                                       # ignores U: biased
    g = m.grid()
    t = f(g) - f(g).mean()
    none = m.sensitivity(a_grid=g, r2_y=0.0, r2_a=0.0)
    assert np.allclose(none["bias_bound"], 0)
    r = m.sensitivity(a_grid=g, r2_y=r2_y, r2_a=r2_a)
    assert np.mean((r["lo"] <= t) & (t <= r["hi"])) == 1.0
    rv = m.robustness_value(g[5], g[-5])
    assert 0 < rv["rv"] < 0.5
    with pytest.raises(ValueError, match="rho"):
        m.robustness_value(g[5], g[-5], rho=0)
    with pytest.raises(ValueError, match="level"):
        m.sensitivity(level=95)
    assert m.robustness_value(g[5], g[-5], level=0.95)["rv"] < rv["rv"]
    b = m.benchmark(["x0"], k=2)
    assert b.r2_y.iloc[0] > 0.1 and b.r2_a.iloc[0] > 0.1


def test_placebo_outcome_and_stability():
    from drcurves import placebo_outcome, stability_check
    from drcurves.simulate import sim_nonlinear
    X, A, Y, _ = sim_nonlinear(n=800, curve="inverted_u_centred", seed=4)
    main = fit_dose_response(X, A, Y)
    rng = np.random.default_rng(0)
    pl = placebo_outcome(X, A, X[:, 0] + rng.normal(size=800), main=main)   # depends on X only
    assert pl["relative"] < 0.5
    st = stability_check(X, A, Y, n_seeds=2)
    assert st["curves"].shape[0] == 2 and np.isfinite(st["ratio"])
    with pytest.raises(ValueError, match="n_seeds"):
        stability_check(X, A, Y, n_seeds=1)


def test_iv_zero_first_stage_check_catches_a_direct_path():
    from drcurves import iv_checks
    rng = np.random.default_rng(0)
    n = 1200
    X = rng.normal(size=(n, 2))
    Z = rng.normal(size=n)
    unaffected = rng.random(n) < 0.5                       # z does not move these rows' dose
    A = X[:, 0] + np.where(unaffected, 0.0, 0.8) * Z + rng.normal(size=n)
    for direct, rejects in [(0.0, False), (0.6, True)]:
        Y = A + X[:, 1] + direct * Z + rng.normal(size=n)
        c = iv_checks(X, Z, A, Y=Y, subset=unaffected)
        assert c["subset_first_stage"]["p_value"] > 0.01
        assert (c["subset_reduced_form"]["p_value"] < 1e-4) == rejects


def test_monotone_rearrangement_and_shape_test():
    from drcurves.pooled import _rearrange
    from drcurves.simulate import sim_iv, sim_nonlinear
    v = np.array([3.0, 1.0, np.nan, 2.0])
    assert np.array_equal(_rearrange(v, "increasing"), [1.0, 2.0, np.nan, 3.0], equal_nan=True)

    def f(a):
        return -0.9 * np.log1p(np.exp(2.5 * a)) / 2.5
    X, Z, A, Y, _ = sim_iv(n=1500, seed=3, curve=f)
    m = fit_dose_response(X, A, Y, z=Z, monotone="decreasing")
    g = m.grid()
    t = f(g) - f(g).mean()
    est, _ = m.curve(g, centre=True)
    raw, _ = m.curve(g, centre=True, monotone=False)
    assert np.all(np.diff(est) <= 0)
    assert np.sqrt(np.mean((est - t) ** 2)) <= np.sqrt(np.mean((raw - t) ** 2)) + 1e-12   # never worse
    e, lo, hi, _ = m.band(g, centre=True)
    assert np.all(np.diff(lo) <= 0) and np.all(np.diff(hi) <= 0) and np.all(lo <= hi)
    assert np.all(np.diff(m.draws(g, n_draws=20), axis=1) <= 0)
    assert m.shape_test("decreasing")["consistent"] and not m.shape_test("increasing")["consistent"]
    with pytest.raises(ValueError, match="increasing order"):
        m.curve(g[::-1])
    X, A, Y, _ = sim_nonlinear(n=1500, curve="inverted_u_centred", seed=1)
    u = fit_dose_response(X, A, Y)
    assert not u.shape_test("increasing")["consistent"] and not u.shape_test("decreasing")["consistent"]


def test_binary_outcome():
    from drcurves import ProbabilityRegressor
    from drcurves.simulate import sim_binary
    X, A, Y, f = sim_binary(n=1500, seed=1, base=-1.5)
    m = fit_dose_response(X, A, Y, monotone="decreasing")
    assert m.outcome_ == "binary" and m.bounds == (0.0, 1.0)
    g = m.grid()
    est, lo, hi, _ = m.band(g)
    assert np.all((lo >= 0) & (hi <= 1)) and np.all(np.diff(est) <= 0)
    assert np.sqrt(np.mean((est - f(g)) ** 2)) < 0.06
    assert np.all((m.draws(g, n_draws=50) >= 0) & (m.draws(g, n_draws=50) <= 1))
    c, _ = m.curve(g, centre=True)                        # shapes are not clipped
    assert c.min() < 0
    assert fit_dose_response(X, A, Y, outcome="continuous").outcome_ == "continuous"
    with pytest.raises(ValueError, match="0 and 1"):
        fit_dose_response(X, A, Y + 1, outcome="binary")
    one = ProbabilityRegressor().fit(X[:20], np.ones(20))   # a fold with a single class
    assert np.all(one.predict(X[:5]) == 1.0)


def test_group_curves_tables():
    from drcurves import plot_group_curves
    from drcurves.simulate import sim_binary
    rng = np.random.default_rng(0)
    X, A, Y, _ = sim_binary(n=3000, seed=4)
    intent = pd.DataFrame({"intent": [f"i{k}" for k in rng.integers(0, 8, 3000)]})
    m = fit_dose_response(X, A, Y, groups=intent, monotone="decreasing")
    curves, groups = m.group_curves(n_points=20)
    assert len(groups) == 8 and len(curves) == 8 * 20 and set(groups.columns) >= {"intent", "n", "change_at_end"}
    for _, d in curves.groupby("intent"):
        assert np.isclose(d.step.sum(), d.change.iloc[-1])                  # steps add up to the change
        assert d.change.iloc[0] == 0 and d.change_lo.iloc[0] == 0
        assert np.all(d.change_lo <= d.change + 1e-12) and np.all(d.change <= d.change_hi + 1e-12)
        assert np.all((d.curve_lo >= 0) & (d.curve_hi <= 1))
        lo, hi = m.support(("i0",)) if d.intent.iloc[0] == "i0" else (d.dose.min(), d.dose.max())
        assert np.isclose(d.dose.min(), lo) and np.isclose(d.dose.max(), hi)
    pt, _ = m.group_curves(n_points=20, band="pointwise")
    assert (pt.change_hi - pt.change_lo).mean() < (curves.change_hi - curves.change_lo).mean()
    fixed, g2 = m.group_curves(n_points=20, reference=0.0)
    assert np.allclose(g2.reference_dose, 0.0, atol=1e-9) or (g2.reference_dose != 0).sum() < 8
    import matplotlib
    matplotlib.use("Agg")
    plot_group_curves(curves, y="change_pct", threshold=-10)


def test_discrete_dose_grid_uses_observed_levels():
    rng = np.random.default_rng(2)
    n = 1500
    X = rng.normal(size=(n, 2))
    A = rng.choice([4.99, 5.99, 6.99, 7.99], n)
    Y = 10 - (A - 4.99) + X[:, 0] + rng.normal(size=n)
    G = pd.DataFrame({"product": rng.choice(["a", "b"], n)})
    m = fit_dose_response(X, A, Y, groups=G, monotone="decreasing")
    assert np.allclose(m.grid(), [4.99, 5.99, 6.99, 7.99])
    curves, groups = m.group_curves(reference=6.2)
    assert set(np.round(curves.dose, 2)) == {4.99, 5.99, 6.99, 7.99}
    assert np.allclose(groups.reference_dose, 5.99)


def test_plugin_estimator_and_compare_fits():
    from drcurves import bootstrap_curves, compare_fits, plot_group_curves
    from drcurves.simulate import sim_did
    X, A, Ys, f = sim_did(n=1200, seed=1)
    G = pd.DataFrame({"intent": np.random.default_rng(0).choice(["a", "b", "c"], 1200)})
    m = fit_dose_response(X, A, Ys[1], estimator="plugin")
    g = m.grid(n=20)
    e, se = m.curve(g, centre=True)
    assert m.estimator_ == "plugin" and np.isfinite(e).all() and np.isnan(se).all()
    assert np.isnan(m.band(g)[1]).all()
    for call in (lambda: m.optimal_dose(g), lambda: m.shape_test("increasing"), lambda: m.sensitivity()):
        with pytest.raises(ValueError, match="plugin"):
            call()
    b = bootstrap_curves(prepare_X(X), A, Ys[1], None, None, g, n_boot=2, estimator="plugin")[None]
    assert np.isfinite(b["lo"]).all()
    specs = {"S-learner": {"estimator": "plugin"}, "DR": {}, "DR DiD": {"y_pre": Ys[0]},
             "DR lagged": {"y_pre": Ys[0], "design": "lagged"}}
    curves, groups, fits = compare_fits(X, A, Ys[1], specs, groups=G, n_points=15)
    assert set(curves.spec) == set(specs) and len(groups) == 4 * 3 and set(fits) == set(specs)
    assert curves[curves.spec == "S-learner"].change_lo.iloc[1:].isna().all()
    assert curves[curves.spec == "DR"].change_lo.notna().all()
    import matplotlib
    matplotlib.use("Agg")
    plot_group_curves(curves, hue="spec")


def test_group_curves_at_tiers_with_per_group_reference():
    rng = np.random.default_rng(3)
    tiers = np.array([1, 2, 4, 8, 16, 24, 48.0])
    rows = []
    for k, tier in enumerate([2.0, 8.0, 24.0]):               # each intent waits around its own SLA
        n = 700
        x = rng.normal(size=(n, 2))
        w = tier * np.exp(0.6 * rng.normal(size=n) + 0.2 * x[:, 0])
        y = 4 - 0.4 * np.log(w) + 0.3 * x[:, 0] + rng.normal(size=n)
        rows.append(pd.DataFrame({"intent": f"i{k}", "x0": x[:, 0], "x1": x[:, 1], "logw": np.log(w), "y": y}))
    df = pd.concat(rows, ignore_index=True)
    m = fit_dose_response(df[["x0", "x1"]], df.logw, df.y, groups=df[["intent"]], monotone="decreasing")
    current = {"i0": np.log(2.0), "i1": np.log(8.0), "i2": np.log(24.0)}
    curves, groups = m.group_curves(doses=np.log(tiers), reference=current)
    for _, d in curves.groupby("intent"):
        lo, hi = m.support((d.intent.iloc[0],))
        assert np.all((d.dose >= lo - 1e-9) & (d.dose <= hi + 1e-9)) and set(np.round(np.exp(d.dose), 6)) <= set(tiers)
    ref = dict(zip(groups.intent, groups.reference_dose))
    assert np.isclose(ref["i1"], np.log(8.0)) and np.isclose(ref["i2"], np.log(24.0))
    with pytest.warns(UserWarning, match="left out"):
        c, _ = m.group_curves(doses=np.log([1.0, 2.0, 48.0]))         # only i0 saw two of these
    assert set(c.intent) == {"i0"}
    with pytest.raises(ValueError, match="no group"):
        m.group_curves(doses=np.log([100.0, 200.0]))
