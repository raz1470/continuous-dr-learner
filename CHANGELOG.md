# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/). Before 1.0, minor versions may change the API.

## [0.2.0] - unreleased

### Added

- `design="iv"` in `fit_dose_response` (`z=`, optional `first_stage=`): a control function
  (Imbens & Newey 2009) for a confounder you can't measure, given an instrument. The cross-fitted
  first-stage residual is added to the confounders. `diagnostics()["first_stage"]` reports the
  instrument's partial R-squared and an approximate F; F < 10 warns (a rough guide only). Needs a
  continuous dose. The analytic bands ignore the first-stage error and are too narrow under IV;
  use `bootstrap_curves(..., z=)`, which refits the first stage in every replicate.
- `iv_checks`: relevance, placebo and zero-first-stage checks for an instrument;
  `drcurves.simulate.sim_iv`.
- Per-group dose ranges: `support(path)`, `grid(path)` and `supports()` on the fitted model
  (`grid` returns the observed values for a dose with at most 30 of them, such as price points;
  a group's range never extends past the range the curve was fitted on),
  and `outside_support=` (`"warn"`, `"mask"` or `"ignore"`) in `fit_dose_response` and
  `HierarchicalDoseResponse`.
- Diagnostics, as functions and as model methods: `report()`, `balance()`, `overlap_by_dose()`,
  `nuisance_fit()` (out-of-fold R-squared; calibration of the dose density) and
  `confounder_map()`; `placebo_outcome` and `stability_check`; `plot_balance` and
  `plot_confounder_map`.
- Sensitivity to a confounder you didn't measure (Chernozhukov et al. 2022): `sensitivity()`,
  `robustness_value()`, `benchmark()` and `plot_sensitivity`. Approximate for a nonlinear dose
  model; not defined under `design="iv"`.
- Binary outcomes: `outcome="auto"` (the default) detects a 0/1 outcome, whose curve is the
  probability P(Y(a) = 1). Its outcome model is then a classifier (`ProbabilityRegressor`
  around `default_classifier()`), and curves, draws and bands are clipped to [0, 1]
  (`HierarchicalDoseResponse(bounds=)`). `default_classifier` takes `categorical_features=`;
  `drcurves.simulate.sim_binary`.
- `group_curves()` and `plot_group_curves`: every group's curve on its own dose range, its change
  from a reference dose (in outcome units and in %) and from the previous dose, with simultaneous
  or pointwise bands, as one table per group-dose and one per group; small-multiple plots.
  `doses=` evaluates at fixed doses (e.g. SLA tiers) inside each group's range, and `reference=`
  takes a dict for a per-group reference (e.g. each intent's current SLA).
- `estimator="plugin"` in `fit_dose_response` and `bootstrap_curves`: the S-learner
  (g-computation) with the same pooling, ranges, shapes and designs, but no analytic bands.
  `compare_fits()` fits several approaches on the same data and stacks their per-group tables;
  `plot_group_curves(..., hue="spec")` overlays them.
- `experiments/plasmode_intents.py`: on your own rows, a known per-group curve, and the
  S-learner, DR, rearranged and projected curves compared per group.
- Monotone curves: `monotone="increasing"` or `"decreasing"` in `fit_dose_response` (or on the
  model, or per call) rearranges every curve, draw, band and plot (Chernozhukov, Fernández-Val &
  Galichon 2010). `shape_test()` checks whether a monotone curve fits inside the simultaneous band.
- `bootstrap_curves(..., scheme=)`: `"half"` or `"resample"`.
- `HierarchicalDoseResponse.row_weights()`, `GPS.pit()`, `capped_weights()`, and
  `Nuisances.a_hat` and `Nuisances.pit`.

### Changed

- `bootstrap_curves` half-samples by default when it refits the nuisance models (see Fixed), so
  the same seed gives different bands from 0.1.0. The band is centred on the full-sample curve.
- `coverage_check` keeps every row once and draws new outcome noise in each replication (a fixed
  design) instead of resampling rows, so it now measures coverage given your observed X and doses.
- `curve`, `band`, `draws` and `contrast` on a group path warn when a dose lies outside the doses
  that group observed. Set `outside_support="ignore"` for the 0.1.0 behaviour.
- `optimal_dose` searches only the group's own dose range unless `within_support=False`, and
  returns a `support` key.
- `plot` with one path and no `a_grid` draws that group's own range, and draws a group's curve
  dotted beyond it.
- A 0/1 outcome now gets a classifier as its default outcome model and bounded curves; pass
  `outcome="continuous"` for the 0.1.0 behaviour.
- `model.diagnostics()` is now a method of `HierarchicalDoseResponse` rather than a function
  attached at fit time; the result is unchanged.

### Fixed

- `bootstrap_curves` with `refit_nuisances=True` resampled rows with replacement. Copies of a row
  landed on both sides of the nuisance models' internal splits (the stacking blend, the dose
  model's residual split, boosting's early stopping), so residuals looked too small and the
  weights exploded: across 3 datasets of `sim_nonlinear` (n=2,000), the 99th percentile of the
  weights was 6.7-7.5 on the original rows, 1,357-639,921 on a resample and 5.3-11.8 on a
  half-sample (`experiments/check_duplicate_leak.py`).
- `coverage_check` had the same problem (see Changed).

## [0.1.0] - 2026-11-18

First public release, alongside the article *Estimating Continuous Treatment Effects: Doubly Robust
Dose-Response Curves*.

### Estimation

- `fit_dose_response`: cross-fitted outcome and dose models, the doubly robust pseudo-outcome of
  Kennedy et al. (2017), and penalised splines, in one call.
- `HierarchicalDoseResponse`: curves for one population or many groups, partially pooled across a
  nested hierarchy (region → store), with penalties tuned by GCV. `pooling="none"` and
  `"complete"` for comparison.
- `default_model()`: a stack of spline-ridge regression and early-stopped gradient boosting, the
  default for every nuisance model.
- Weights: `GPS` (density-based, location-scale with a KDE residual), `DiscreteGPS` (used
  automatically for a dose with up to 30 distinct values; rare levels merged and a defensive
  mixture keeps the ends stable) and `BalancingWeights` (entropy balancing, population curve only).
- Designs with a pre-period outcome: `y_pre=` for difference-in-differences and `design="lagged"`
  to adjust for the lagged outcome instead.

### Reading the curves

- `curve`, `band` (pointwise or simultaneous), `draws`, `contrast`, `optimal_dose` and `plot`.
- Bands include the variance from estimating m(a) (`nuisance_var=True`, Kennedy et al. 2017).
- A group with no data gets its parent's curve with a predictive band that adds the spread between
  groups.
- `diagnostics()`: weight distribution, effective sample size, fitted dose range and penalties.

### Checks

- `coverage_check`: plasmode simulation on your own data; returns coverage and calibrated critical
  values for `band(critical=...)`.
- `bootstrap_curves`: percentile bootstrap that refits the whole pipeline.
- `placebo_check`: the curve on two pre-periods, judged by its size relative to the effect.
- Input checks: mismatched lengths, a constant or missing dose, groups with fewer than 10 rows, a
  point mass in the dose, and poor overlap after fitting.

### Known limitations

- The 95% bands are slightly optimistic: 75–93% coverage in our simulations, mostly from the bias
  left by capping the weights. Run `coverage_check` before relying on them.
- Groups must be nested; crossed groupings (store × channel) aren't supported.
- `drcurves.riesz` (learned Riesz weights) is experimental and not part of the public API.

[0.1.0]: https://github.com/raz1470/continuous-dr-learner/releases/tag/v0.1.0
