"""Curves and harm tables for every group, ready for an analyst to set per-group thresholds.

:func:`group_curves` evaluates each group on its own dose range and returns two tables: one row per
group and dose (the curve, the change from a reference dose, the step from the previous dose, all
with bands) and one row per group (its range, size and the change across it).
:func:`plot_group_curves` draws them as small multiples.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def _band(est, D, level, simultaneous):
    """Band for ``est`` from draws ``D`` (n_draws x grid): sup-t over the grid, or pointwise."""
    sd = D.std(axis=0)
    ok = sd > 1e-12 * max(1.0, float(np.nanmax(np.abs(est))) if np.isfinite(est).any() else 1.0)
    if simultaneous and ok.any():
        dev = np.abs(D[:, ok] - D[:, ok].mean(axis=0)) / sd[ok]
        crit = float(np.quantile(dev.max(axis=1), level))
    else:
        crit = float(norm.ppf(0.5 + level / 2))
    return est - crit * sd, est + crit * sd


def group_curves(model, level=-1, n_points=50, reference="low", band="simultaneous", ci=0.95,
                 n_draws=4000, include_overall=False, seed=0, doses=None):
    """Each group's curve on its own dose range, with its change from a reference dose.

    Parameters
    ----------
    model : HierarchicalDoseResponse
        A fitted model with groups (or without, for one curve).
    level : int, default -1
        Hierarchy level to tabulate (0 = top, -1 = the leaves).
    n_points : int, default 50
        Doses per group, evenly spaced over its support (a discrete dose is
        evaluated at its observed values instead).
    reference : {"low", "high"}, float or dict, default "low"
        Dose that changes are measured from: each group's lowest or highest
        supported dose; one dose for all groups; or a dict giving each group
        its own (keyed by the group's name at ``level``, e.g. each intent's
        current SLA). A group that never saw its reference dose is measured
        from its nearest evaluated dose, shown in ``reference_dose``.
    band : {"simultaneous", "pointwise"}, default "simultaneous"
        Simultaneous bands hold for a group's whole curve at once, which is
        what reading off where a curve crosses a threshold needs.
    ci : float, default 0.95
        Band level.
    n_draws : int, default 4000
        Curves drawn per group for the bands.
    include_overall : bool, default False
        Add the model's global curve as a group named "All". Under partial
        pooling that is a "typical group" curve with a loosely pinned level,
        not the population curve: for that, fit with ``groups=None``.
    seed : int, default 0
        Random seed.
    doses : array-like, optional
        Evaluate at these doses instead of an even grid (e.g. the SLA tiers),
        keeping for each group only those inside its own support. A group with
        fewer than two of them inside is left out and listed in a warning.

    Returns
    -------
    curves : pandas.DataFrame
        One row per group and dose: the group's level columns, ``dose``,
        ``curve`` (+ ``curve_lo``, ``curve_hi``), ``change`` (curve minus the
        curve at the reference dose, + ``change_lo``, ``change_hi``),
        ``change_pct`` (change as a percentage of the curve at the reference,
        + bands; NaN when that curve can be 0 or negative), and ``step`` (change
        from the previous dose; ``step`` summed up a group's rows is its
        ``change``). The model's ``monotone`` and ``bounds`` settings apply.
    groups : pandas.DataFrame
        One row per group: level columns, ``n`` (rows), ``dose_lo``,
        ``dose_hi``, ``reference_dose``, ``curve_at_reference`` and
        ``change_at_end`` (+ bands), the change at the far end of its range.
    """
    if band not in ("simultaneous", "pointwise"):
        raise ValueError('band must be "simultaneous" or "pointwise".')
    names = list(getattr(model, "group_names_", None) or [])
    if model.level_keys_:
        sup = model.supports(level)
        depth = len(sup.path.iloc[0])
        cols = names[:depth] if len(names) >= depth else [f"level_{i}" for i in range(depth)]
        paths = [(tuple(p), int(n)) for p, n in zip(sup.path, sup.n)]
    else:
        cols, paths = [], []
    if include_overall or not paths:
        paths = [(None, int(model.n_))] + paths
    simultaneous = band == "simultaneous"
    rows, summary, skipped = [], [], []
    for k, (path, n) in enumerate(paths):
        g = model.grid(path, n_points)
        if doses is not None:
            lo, hi = model.support(path)
            d = np.unique(np.asarray(doses, float))
            g = d[(d >= lo - 1e-9 * max(hi - lo, 1)) & (d <= hi + 1e-9 * max(hi - lo, 1))]
            if len(g) < 2:
                skipped.append("All" if path is None else " / ".join(map(str, path)))
                continue
        ref = reference
        if isinstance(reference, dict):
            key = None if path is None else path[-1]
            ref = reference.get(key, reference.get(path, "low"))
        if isinstance(ref, str):
            if ref not in ("low", "high"):
                raise ValueError('reference must be "low", "high", a dose or a dict of doses.')
            r = 0 if ref == "low" else len(g) - 1
        else:
            if getattr(model, "levels_", None) is None and doses is None:   # continuous: add the dose
                g = np.unique(np.clip(np.append(g, float(ref)), g[0], g[-1]))
            r = int(np.argmin(np.abs(g - float(ref))))         # else the nearest evaluated dose
        est, _ = model.curve(g, path)
        D = model.draws(g, path, n_draws, seed=seed + k)
        c_lo, c_hi = _band(est, D, ci, simultaneous)
        if model.bounds is not None:
            c_lo, c_hi = np.clip(c_lo, *model.bounds), np.clip(c_hi, *model.bounds)
        H = D - D[:, [r]]
        ch = est - est[r]
        ch_lo, ch_hi = _band(ch, H, ci, simultaneous)
        ch_lo[r] = ch_hi[r] = 0.0 if np.isfinite(ch_lo).any() else np.nan   # no bands for the S-learner
        nan = np.full(len(g), np.nan)
        pct, p_lo, p_hi = nan, nan, nan
        if est[r] > 0:
            pct = 100 * ch / est[r]
            if np.all(D[:, r] > 0):                       # False with no draws (S-learner): no bands
                p_lo, p_hi = _band(pct, 100 * H / D[:, [r]], ci, simultaneous)
                p_lo[r] = p_hi[r] = 0.0
        step = np.r_[0.0, np.diff(est)]
        label = ("All",) * len(cols) if path is None else path
        lab = dict(zip(cols, label)) if cols else {"group": "All"}
        rows.append(pd.DataFrame({**{c: [v] * len(g) for c, v in lab.items()}, "dose": g, "curve": est,
                                  "curve_lo": c_lo, "curve_hi": c_hi, "change": ch, "change_lo": ch_lo,
                                  "change_hi": ch_hi, "change_pct": pct, "change_pct_lo": p_lo,
                                  "change_pct_hi": p_hi, "step": step}))
        end = len(g) - 1 if r == 0 else 0
        summary.append({**lab, "n": n, "dose_lo": float(g[0]), "dose_hi": float(g[-1]),
                        "reference_dose": float(g[r]), "curve_at_reference": float(est[r]),
                        "change_at_end": float(ch[end]), "change_at_end_lo": float(ch_lo[end]),
                        "change_at_end_hi": float(ch_hi[end])})
    if not rows:
        raise ValueError("no group has two of the requested doses inside its own range; "
                         "see model.supports().")
    if skipped:
        import warnings
        warnings.warn(f"{len(skipped)} group(s) have fewer than two of the requested doses inside their "
                      f"own range and are left out: {', '.join(skipped[:10])}"
                      + (" ..." if len(skipped) > 10 else ""), stacklevel=2)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(summary)


def compare_fits(X, A, Y, specs, groups=None, n_points=50, reference="low", band="simultaneous",
                 doses=None, **common):
    """Fit several approaches on the same data and stack their per-group tables.

    For seeing how much the answer depends on the approach: the S-learner
    against the doubly robust curve, or measured confounders against the
    lagged outcome, difference-in-differences or an instrument. Approaches
    that disagree tell you the answer rests on which assumption holds, not
    which one is right; the diagnostics and the placebo, instrument and
    sensitivity checks speak to that.

    Parameters
    ----------
    X, A, Y : array-like
        As for :func:`fit_dose_response`.
    specs : dict
        ``name -> dict`` of keyword arguments for :func:`fit_dose_response`
        that differ between approaches, e.g.
        ``{"S-learner": {"estimator": "plugin"}, "DR": {}, "DR DiD": {"y_pre": y0}}``.
    groups : DataFrame, optional
        Hierarchy, shared by all approaches.
    n_points, reference, band, doses
        As for :func:`group_curves`.
    **common
        Keyword arguments shared by all approaches (``monotone``,
        ``fold_groups``, models, ...).

    Returns
    -------
    curves : pandas.DataFrame
        The :func:`group_curves` tables of every approach, with a ``spec`` column.
    groups_table : pandas.DataFrame
        The per-group summaries, with a ``spec`` column.
    fits : dict
        ``name -> fitted model`` (for ``report()`` and the other checks).
    """
    from . import fit_dose_response
    curves, summaries, fits = [], [], {}
    for name, kw in specs.items():
        m = fit_dose_response(X, A, Y, groups=groups, **{**common, **kw})
        c, g = group_curves(m, n_points=n_points, reference=reference, band=band,
                            include_overall=groups is None, doses=doses)
        curves.append(c.assign(spec=name))
        summaries.append(g.assign(spec=name))
        fits[name] = m
    return pd.concat(curves, ignore_index=True), pd.concat(summaries, ignore_index=True), fits


def plot_group_curves(curves, groups=None, y="change", ncols=5, threshold=None, sharey=True,
                      dose_label="Dose", y_label=None, hue=None):
    """Small multiples of :func:`group_curves`: one panel per group, with its band.

    Parameters
    ----------
    curves : DataFrame
        The ``curves`` table from :func:`group_curves`.
    groups : list, optional
        Group names (values of the last level column) to draw, in order;
        default all. Keep it to a few dozen per figure.
    y : {"change", "change_pct", "curve"}, default "change"
        What to draw.
    ncols : int, default 5
        Panels per row.
    threshold : float, optional
        Draw a reference line at this value (e.g. -1 for one point of harm).
    sharey : bool, default True
        One y scale for all panels, so groups compare at a glance.
    dose_label, y_label : str, optional
        Axis labels.
    hue : str, optional
        Column whose values get one line each per panel, e.g. ``"spec"``
        for the output of :func:`compare_fits`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    if y not in ("change", "change_pct", "curve"):
        raise ValueError('y must be "change", "change_pct" or "curve".')
    level_cols = [c for c in curves.columns if c not in {
        "dose", "curve", "curve_lo", "curve_hi", "change", "change_lo", "change_hi", "change_pct",
        "change_pct_lo", "change_pct_hi", "step", hue}]
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#7c5cd6", "#d64a8a", "#5b6b7f", "#0f9fb8"]
    hues = [None] if hue is None else list(pd.unique(curves[hue]))
    key = level_cols[-1]
    names = list(pd.unique(curves[key])) if groups is None else list(groups)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.1 * nrows), sharey=sharey,
                             squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        for j, h in enumerate(hues):
            d = curves[curves[key] == name]
            d = d if h is None else d[d[hue] == h]
            col = colors[j % len(colors)]
            ax.fill_between(d.dose, d[f"{y}_lo"], d[f"{y}_hi"], color=col, alpha=0.18 if h is None else 0.1,
                            linewidth=0)
            ax.plot(d.dose, d[y], color=col, linewidth=1.8, marker="o" if len(d) <= 12 else None,
                    markersize=3, label=None if h is None else str(h))
        if y != "curve":
            ax.axhline(0, color="#9ca3af", linewidth=0.8)
        if threshold is not None:
            ax.axhline(threshold, color="#eb6834", linewidth=1, linestyle=(0, (4, 3)))
        ax.set_title(str(name), fontsize=9, loc="left")
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    if hue is not None:
        axes.ravel()[0].legend(frameon=False, fontsize=7)
    default = {"change": "Change from reference", "change_pct": "Change from reference (%)", "curve": "Outcome"}
    fig.supxlabel(dose_label, fontsize=10)
    fig.supylabel(y_label or default[y], fontsize=10)
    fig.tight_layout()
    return fig
