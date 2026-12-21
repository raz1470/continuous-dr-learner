# drcurves

**Doubly robust dose-response curves for continuous treatments, for one population or many groups.**

How does the outcome change as the dose changes: discount depth and margin, handle time and
satisfaction, notifications per week and retention? `drcurves` estimates the whole curve, not one
slope, from observational data:

- **Doubly robust.** The curve stays close to the truth if either the outcome model or the dose
  model is right (Kennedy et al. 2017).
- **Many curves at once.** A curve per store, product or customer issue, partially pooled across a
  hierarchy (region → store), so small groups borrow strength from their parents.
- **Continuous or binary outcomes.** A curve of the mean (CSAT, spend) or of a probability
  (satisfied, churned), kept inside [0, 1].
- **Choose your assumption.** Adjust for measured confounders; or, with a pre-period outcome, use
  difference-in-differences (`y_pre=`) when a stable trait you can't measure drives both the dose
  and the outcome, or adjust for the lagged outcome (`design="lagged"`) when doses respond to past
  outcomes; or, with an instrument, use a control function (`z=`) when a confounder you can't
  measure changes over time. Placebo and instrument checks test each design.
- **Can I trust it?** `model.report()` checks balance, overlap along the dose, the models' fit and
  the dose model's calibration in one call. `sensitivity()` bounds how far a confounder you didn't
  measure could move the curve, calibrated against the ones you did.
- **Each group on its own range.** A store's curve is read over the doses that store tried;
  beyond them it warns, masks, or draws the extrapolation dotted.
- **Sensible defaults.** Every nuisance model is a stack of a spline regression and gradient
  boosting, which in our simulations beat boosting alone and the existing packages.

It accompanies the article *Estimating Continuous Treatment Effects: Doubly Robust Dose-Response
Curves*. Early release: the API may change before 1.0.

## Resources

| | |
|---|---|
| 📚 [Documentation](https://raz1470.github.io/continuous-dr-learner/) | User guide, examples and API reference |
| 📖 [Walkthrough](https://raz1470.github.io/continuous-dr-learner/walkthrough.html) | The article: why one slope isn't enough, and the method step by step on simulated data |
| 📓 [One curve](https://github.com/raz1470/continuous-dr-learner/blob/main/examples/01_one_curve.ipynb) | Fit with the defaults and read the results |
| 🏪 [Curves for many groups](https://github.com/raz1470/continuous-dr-learner/blob/main/examples/02_group_curves.ipynb) | A curve per store, pooled across regions |
| 🎯 [Checking the bands](https://raz1470.github.io/continuous-dr-learner/guide/checking_bands.html) | `coverage_check` on your own data |
| 🔬 [Research](https://raz1470.github.io/continuous-dr-learner/research.html) | How often the 95% bands contain the true curve |
| 📝 [Changelog](https://github.com/raz1470/continuous-dr-learner/blob/main/CHANGELOG.md) | What changed in each release |

## Install

```bash
pip install drcurves
pip install "drcurves[plot]"    # adds matplotlib for model.plot()
```

## Quick start

```python
import numpy as np
from drcurves import fit_dose_response
from drcurves.simulate import sim_nonlinear

X, A, Y, truth = sim_nonlinear(n=3000, curve="inverted_u_centred", seed=1)

model = fit_dose_response(X, A, Y)          # cross-fit, doubly robust, smooth curve
print(model.diagnostics())                  # overlap and fit checks: read these first

grid = np.linspace(*np.quantile(A, [0.05, 0.95]), 50)
est, se = model.curve(grid)                 # curve and pointwise standard errors
est, lo, hi, _ = model.band(grid)           # 95% band for the whole curve
lift, se = model.contrast(-1.0, 0.0)        # effect of moving the dose from -1 to 0
best = model.optimal_dose(grid)             # dose that maximises the outcome, with an interval
model.plot(truth=truth)                     # needs matplotlib
```

## Many groups

```python
from drcurves.simulate import sim_hierarchical
df, _, _ = sim_hierarchical(seed=0)         # region, store, x0..x2, A, Y

model = fit_dose_response(df[["x0", "x1", "x2"]], df["A"], df["Y"],
                          groups=df[["region", "store"]])       # top -> bottom
store_grid = model.grid(("r0", "r0_s03"))        # the doses this store actually tried
store, se = model.curve(store_grid, ("r0", "r0_s03"))   # its curve, shrunk toward its region
region, _ = model.curve(model.grid(("r0",)), ("r0",))
new, _ = model.curve(model.grid(("r0",)), ("r0", "unseen"))   # a new store gets its region's curve
model.plot(paths=[("r0",), ("r0", "r0_s03")])
```

| Your data | `groups=` | What you get |
|---|---|---|
| One population | `None` | One curve |
| Groups, no hierarchy | `df[["store"]]` | One curve per store, shrunk toward the overall curve |
| Nested hierarchy | `df[["region", "store"]]` | Stores shrunk toward their region, regions toward the overall curve |

Levels must be nested; crossed groupings (store × channel) aren't supported. Shrinkage acts on each
group's shape; its overall level is left nearly free. `path=None` under partial pooling is a
"typical group" curve; for the population average, fit with `groups=None`.

**A table and a chart per group.** For setting a threshold per group (an SLA per intent, say),
`group_curves` evaluates every group on its own range and measures the change from a reference
dose, with simultaneous bands, so where a curve crosses a level can be read off with its
uncertainty:

```python
curves, groups = model.group_curves(reference="low")   # change from each group's shortest wait
curves.columns   # intent, dose, curve (+ bands), change, change_pct (+ bands), step
groups.columns   # intent, n, dose_lo, dose_hi, reference_dose, curve_at_reference, change_at_end (+ bands)

from drcurves import plot_group_curves
plot_group_curves(curves, groups=["card_lost", "fraud"], y="change_pct", threshold=-1)
```

To report at fixed doses, such as SLA tiers, against each group's current setting:

```python
tiers = np.log([1, 2, 4, 8, 16, 24, 48])           # fitted on log(wait in hours)
current = dict(zip(sla.intent, np.log(sla.hours)))  # each intent's current SLA
curves, groups = model.group_curves(doses=tiers, reference=current)
```

Each group keeps only the doses inside its own range, so an 8-hour intent that never saw 1-hour
waits gets no 1-hour row.

`change` is in the outcome's units (percentage points for a binary outcome), `change_pct` relative
to the curve at the reference dose, and `step` the change from the previous dose (the steps add up
to `change`). The model's `monotone` and `bounds` settings carry through.

**Each group's own dose range.** Stores rarely all try the same doses. Past the doses a store
observed, its curve is its region's shape plus an offset: an extrapolation for that store. So
read each group on its own range:

```python
model.support(("r0", "r0_s03"))      # (lo, hi): 1st-99th percentile of that store's doses
model.grid(("r0", "r0_s03"))         # 100 doses across it
model.supports()                     # every store's range, and its share of the overall range
```

Evaluating a group outside its range warns (`outside_support="warn"`, the default).
`outside_support="mask"` returns NaN there instead; `optimal_dose` searches only inside the
group's range unless you pass `within_support=False`; `plot` draws the extrapolated part dotted.

## Outcomes

| Outcome | The curve is | Example |
|---|---|---|
| Continuous, count or score | the mean, E[Y(a)] | CSAT 1-5, spend, contacts |
| Binary (0/1) | the probability, P(Y(a) = 1) | satisfied (CSAT 4-5), churned, complained |

A 0/1 outcome is detected (`outcome="auto"`; set `"binary"` or `"continuous"` to choose). For it,
the outcome model is a classifier (`ProbabilityRegressor` around `default_classifier()`), and
curves, draws and bands are clipped to [0, 1]. In simulation the classifier matched a regressor
for a common outcome and did better for a rare one (16% prevalence: RMSE 0.026 vs 0.031, 95%
bands covering 80% vs 65% of doses). Under `design="did"` the outcome is a change, so it is
continuous. Survival or time-to-event outcomes aren't supported.

The dose can be continuous (wait time, discount %) or take a few values (price points, bonus tiers:
up to 30 distinct values, detected automatically); a dose with few values is weighted with
`DiscreteGPS` and `grid()` returns its observed values. A heavily skewed dose (balances, spend)
fits better on a log scale (`np.log1p(A)`); read the curve's x axis on that scale. A dose that is
often exactly zero (no bonus, no discount) next to a continuous range is a point mass the
continuous weights can't represent: analyse "any dose" separately, or the positive doses only.

## Comparing approaches, including the S-learner

`estimator="plugin"` gives the S-learner (g-computation): the outcome model's prediction at each
dose, averaged over each group's rows, with the same pooling, ranges, shapes and designs as the
doubly robust curve but without its correction for the outcome model's errors. `compare_fits`
fits several approaches on the same data and stacks their per-group tables:

```python
from drcurves import compare_fits, plot_group_curves
specs = {"S-learner": {"estimator": "plugin"},
         "DR": {},
         "DR lagged": {"y_pre": Y_pre, "design": "lagged"},
         "DR DiD": {"y_pre": Y_pre},
         "DR IV": {"z": Z}}
curves, groups, fits = compare_fits(X, A, Y, specs, groups=df[["intent"]], monotone="decreasing")
plot_group_curves(curves, groups=["card_lost", "fraud"], hue="spec")
fits["DR"].report()
```

Approaches that disagree tell you the answer depends on which assumption holds, not which one is
right; the diagnostics and the placebo, instrument and sensitivity checks speak to that.

The S-learner has no analytic bands (its curves come with NaN standard errors; use
`bootstrap_curves(..., estimator="plugin")`), and its error is the outcome model's. In simulation
with the default outcome model it held its own: on `sim_nonlinear` its RMSE was 0.07-0.12 against
DR's 0.12-0.19, and with 50 confounders 0.12 against 0.11. With boosting alone as the outcome
model, the usual S-learner, regularisation and confounding leaked into the curve: RMSE 1.09-1.12
against DR's 0.50-0.61, with the curve's range overstated by 23-27%. DR stays the default.

## Monotone curves

When the direction is known from outside the data (longer waits never raise satisfaction), say so
once and every curve, draw, band and plot respects it:

```python
model = fit_dose_response(X, A, Y, monotone="decreasing")
model.shape_test("decreasing")     # {"consistent": True, ...}: a decreasing curve fits the band
model.curve(grid, monotone=False)  # the unconstrained curve, for comparison
```

The curve is rearranged: its values are sorted along the dose, and the band's lower and upper
limits are sorted separately (Chernozhukov, Fernández-Val & Galichon 2010). Rearranging never moves
the estimate further from a true monotone curve and the sorted band keeps its coverage; it mostly
tidies the noisy ends and small groups. `shape_test` checks whether any monotone curve fits
inside the 95% simultaneous band, so a rejection is a real test of the shape. Imposing a shape
that is false biases the curve: impose it from domain knowledge, and report the test.

## Can I trust the curve?

```python
model.report()                        # every check below, marked ok / warn / info
model.balance()                       # each confounder's link to the dose, before and after weighting
model.overlap_by_dose()               # effective sample size along the dose: where support runs out
model.nuisance_fit()                  # out-of-fold R2 of both models; is the dose density calibrated?
model.confounder_map()                # what drives the dose, the outcome, or both

from drcurves import placebo_outcome, stability_check
placebo_outcome(X, A, last_month_Y, main=model)   # should be flat
stability_check(X, A, Y, n_seeds=5)               # does the curve move with the seed?

# A confounder you didn't measure: how strong would it need to be?
model.benchmark(["tenure"])                         # partial R2 of an observed confounder
model.sensitivity(r2_y=0.05, r2_a=0.05)             # bias bound and bias-aware band per dose
model.robustness_value(a_from=2, a_to=6)            # strength that would explain the contrast away
```

- **Balance.** For continuous doses, the weighted correlation (or, for a category, the
  correlation ratio, corrected for its number of levels) between each confounder and the dose
  should fall after weighting. The weights are capped at their 99th percentile to keep the
  variance down, so some imbalance usually remains and the outcome model corrects for it;
  `report()` marks this as info, and warns only if weighting made a confounder worse.
- **Confounder map.** Permutation importance for the dose against importance for the outcome.
  High on both: the confounders that matter. High on the dose only: close to an instrument; it
  adds variance and can amplify hidden bias, so consider dropping it.
- **Sensitivity.** Omitted-variable bias bounds for debiased estimators (Chernozhukov et al. 2022),
  applied to each point of the curve: a hidden confounder that explains `r2_y` of the outcome's
  remaining variance and `r2_a` of the dose's can move the curve by roughly the returned bound.
  The link between `r2_a` and the bound is exact for a linear dose model and approximate
  otherwise, so read the bounds as an order of magnitude. `benchmark` calibrates the inputs
  against a confounder you did measure. Not defined under `design="iv"`.

## Choosing the assumption

```python
# Measured confounders explain who got which dose (the default)
model = fit_dose_response(X, A, Y_post)

# A stable trait you can't measure drives dose and outcome: difference-in-differences
model = fit_dose_response(X, A, Y_post, y_pre=Y_pre)

# The dose responds to past outcomes: adjust for the lagged outcome instead
model = fit_dose_response(X, A, Y_post, y_pre=Y_pre, design="lagged")

# Placebo for DiD: the curve on two pre-periods should be flat. Judge it by size, not significance.
from drcurves import placebo_check
pc = placebo_check(X, A, Y_pre, Y_prepre, main=model)
pc["relative"]      # largest placebo deviation / range of the real curve; small is good

# A confounder you can't measure, and an instrument z that moves the dose and nothing else:
# control function (Imbens & Newey 2009)
model = fit_dose_response(X, A, Y, z=Z)
model.diagnostics()["first_stage"]   # partial R2 and F of the instrument
from drcurves import iv_checks
iv_checks(X, Z, A, Y=Y, placebos={"last_month": Y_prev}, subset=unaffected_rows)
```

Comparing doses under DiD needs *strong* parallel trends: units on different doses would have
followed the same path had their doses been equal (Callaway, Goodman-Bacon & Sant'Anna 2024).

In simulation ([`experiments/sim_did.py`](https://github.com/raz1470/continuous-dr-learner/blob/main/experiments/sim_did.py)), each design wins in its own world, and the placebo tells
them apart (RMSE of the curve; placebo = largest deviation of the pre-period curve from flat):

| | Adjust for X | Lagged outcome | DiD | Placebo |
|---|---|---|---|---|
| A stable hidden trait drives the dose | 1.06 | 0.29 | **0.04** | 0.03 (flat) |
| The dose responds to past outcomes | 0.24 | **0.05** | 0.16 | 0.16 (not flat) |

A clearly non-flat placebo is a reason to prefer the lagged design, or to report both.

`design="iv"` adds the instrument's first-stage residual (the dose's rank among units with the
same X and z) to the confounders and runs the same doubly robust pipeline (Imbens & Newey 2009),
so it returns a whole curve, where two-stage least squares returns one slope. It needs relevance,
exclusion (z reaches Y only through the dose; untestable) and a first stage that rises with a
single unobservable. The curve is identified only where z spreads the dose for similar units.

In simulation ([`experiments/sim_iv.py`](https://github.com/raz1470/continuous-dr-learner/blob/main/experiments/sim_iv.py); a hidden confounder raises the dose and lowers
the outcome; RMSE of the curve, median of 5 datasets):

| | Adjust for X | `design="iv"` |
|---|---|---|
| Strong instrument (F ≈ 3,400) | 0.59 | **0.05** |
| Medium instrument (F ≈ 380) | 0.93 | **0.08** |
| Weak instrument (F ≈ 17) | 1.00 | **0.16** (noisy: 0.05 to 0.28) |
| Instrument also affects the outcome | **0.36** | 0.42 |

A broken exclusion restriction makes IV worse than not using it, and no check in the data can
detect it. The analytic bands ignore the error in estimating the first stage and are too narrow
under IV: they covered the truth at a median of 72% of doses with a strong instrument, 44% with a
medium one and 16% with a weak one. `bootstrap_curves(..., z=Z)` refits the first stage in every
replicate. In a small check (6 datasets, 30 replicates each;
[`experiments/sim_bootstrap_half.py`](https://github.com/raz1470/continuous-dr-learner/blob/main/experiments/sim_bootstrap_half.py)) its bands contained the truth at
92-100% of doses but were 1.6-9 times as wide as the analytic ones: safe, and probably
conservative with a medium instrument.

## Options worth knowing

- **Models.** `outcome_model=` and `gps=GPS(mean_model=..., scale_model=...)` take any sklearn
  regressor. The default for each is `default_model()`.
- **Weights.** For a continuous dose the default is `GPS()`, density-based weights. `BalancingWeights()`
  (entropy balancing; population curve only) is an alternative. A dose with ≤ 30 distinct values
  (tiers, counts) uses `DiscreteGPS` automatically.
- **Uncertainty.** `band(simultaneous=False)` for pointwise bands; `draws()` for any other summary.
  A group with no data (a new store) gets its parent's curve with a wider, predictive band that adds
  the spread between groups (`predictive=True`, the default). The bands include the variance from
  estimating m(a) (`nuisance_var=True`, Kennedy et al. 2017);
  `bootstrap_curves()` refits the whole pipeline and is the only option that includes
  nuisance-model uncertainty (slow). It half-samples (half the rows, no repeats) because
  duplicated rows leak through the nuisance models' internal splits and blow up the weights;
  without IV its bands still under-covered in our check (80-88% of doses). `coverage_check()` runs a plasmode simulation on your own data
  to check how often the bands cover a known curve, and returns calibrated critical values.
- **Repeated units.** `fold_groups=` keeps a customer's rows in one cross-fitting fold; `cluster=`
  makes the robust covariance types cluster-robust.
- **Inputs.** `X` may be a DataFrame (non-numeric columns are coded) and may contain missing values.
  Errors and warnings flag mismatched lengths, a constant or missing dose, groups with fewer than
  10 rows, a point mass in the dose, and poor overlap after fitting.
- **Speed.** About 45 s for 3,000 rows and 50 confounders on 2 cores; `n_jobs=-1` runs the
  cross-fitting folds in parallel.

## When to use something else

- **One population curve, a few confounders, working in R:** [npcausal](https://github.com/ehkennedy/npcausal)
  (Kennedy's own implementation) is close in accuracy.
- **Staggered adoption with a continuous dose:** [contdid](https://github.com/bcallaway11/contdid) (R) or
  `diff_diff.ContinuousDiD` (Python).
- **You only need an average slope and trust linearity:** DoubleML's partially linear model.
- **Unmeasured confounders with no pre-period and no instrument:** no estimator fixes this; you need
  a different design (a discontinuity or an experiment). `sensitivity()` at least tells you how
  strong the missing confounder would have to be to change your conclusion.

## How it compares

One population curve, 10 simulated datasets per setting. RMSE of the centred curve / share of doses
where the 95% band contains the truth.

| | 5 confounders | 50 confounders | Harder data |
|---|---|---|---|
| **drcurves**, default | **0.06** / 75% | **0.04** / 93% | **0.25** / 75% |
| drcurves, `BalancingWeights()` | 0.07 / 88% | 0.05 / 90% | 0.39 / 18% |
| [npcausal](https://github.com/ehkennedy/npcausal) (R) | 0.08 / 90% | 0.18 / 77% | 0.30 / 13% |
| [causal-curve](https://github.com/ronikobrosly/causal-curve) (Python) | 0.54 / 100% | 0.30 / 100% | 0.44 / 100% |
| drcurves with boosting alone | 0.19 / 94% | 3.43 / 87% | 3.07 / 97% |

The harder data has thresholds, interactions and heavy-tailed noise; there, boosting alone gave the
best outcome model (0.18 with balancing weights, but 43% coverage). No learner wins everywhere,
which is why the default stacks two. causal-curve's bands are 25+ times wider than the others'.
These are our simulations with each package's defaults; treat the ranking as indicative.

## How it works

```
1. cross-fit   mu(x, a) = E[Y | X, A]   and   pi(a | x)  (density of the dose given X)
2. pseudo-outcome   xi = (Y - mu(X, A)) * varpi(A) / pi(A | X) + m(A)
3. regress xi on A with penalised splines:
       theta_store(a) = B(a)' (beta_global + b_region + b_store)
   ridge penalties on the deviations b shrink small groups toward their parent (tuned by GCV)
```

`varpi` is the marginal density of the dose and `m(a)` the outcome model averaged over X. The
pseudo-outcome's mean, given the dose, is the true curve if either nuisance model is right.

## Caveats

- Everything assumes the design you chose is right: unconfoundedness given X, (strong) parallel
  trends for DiD, or a valid instrument for IV. Double robustness protects against a wrong model,
  not a missing variable; `sensitivity()` shows how much a missing one could matter.
- Report curves over the observed dose range, and each group's curve over its own range
  (`model.grid(path)`). Weights are capped at the 99th percentile by default
  (`max_weight_quantile`), trading a little bias for a lot of variance; `model.balance()` shows
  what the capped weights leave for the outcome model to correct.
- The 95% bands are slightly optimistic: in our simulations they contained the true curve 75-93% of
  the time (stores 81%), mostly because capping the weights leaves a small bias. Check with
  `coverage_check` before relying on them; details on the [research page](https://raz1470.github.io/continuous-dr-learner/research.html).
- Experimental, not supported: `drcurves.riesz` (learned Riesz weights).

## Reproduce the article

```bash
pip install -e ".[experiments,dev]"
python experiments/sim1_nonlinear.py
python experiments/sim2_double_robustness.py 30
python experiments/sim3_hierarchical_shrinkage.py 5
python experiments/compare_causal_curve.py 10; python experiments/compare_npcausal.py 10   # npcausal needs R
python experiments/compare_stacked.py 10; python experiments/compare_hard.py 10
python experiments/sim_did.py 10; python experiments/sim_did.py 8 --past-outcome
python experiments/sim_iv.py; python experiments/sim_bootstrap_half.py; python experiments/check_duplicate_leak.py
python experiments/sim4_uncertainty.py single 42; python experiments/sim4_uncertainty.py stores 15
python experiments/sim6_intervals.py 15
python tools/build_article.py      # -> article/index.html
pytest                             # add -m slow for the experimental tests
```

Interval coverage studies are on the [research page](https://raz1470.github.io/continuous-dr-learner/research.html); the API is in the
[documentation](https://raz1470.github.io/continuous-dr-learner/api/index.html); open work is in [`BACKLOG.md`](https://github.com/raz1470/continuous-dr-learner/blob/main/BACKLOG.md).

## References

- Kennedy, Ma, McHugh & Small (2017). Non-parametric methods for doubly robust estimation of continuous treatment effects. *JRSS-B* 79(4).
- Chernozhukov, Fernández-Val & Galichon (2010). Quantile and probability curves without crossing. *Econometrica* 78(3).
- Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis (2022). Long story short: omitted variable bias in causal machine learning. arXiv:2112.13398.
- Imbens & Newey (2009). Identification and estimation of triangular simultaneous equations models without additivity. *Econometrica* 77(5).
- Callaway, Goodman-Bacon & Sant'Anna (2024). Difference-in-differences with a continuous treatment. arXiv:2107.02637.
- Chernozhukov et al. (2018). Double/debiased machine learning. *Econometrics Journal* 21(1).
- Valentin, Detommaso, Li, Opper & Brueckner (2025). On double robustness in double machine learning. NeurIPS 2025 Workshop CauScien.
- Tübbicke (2022). Entropy balancing for continuous treatments. *Journal of Econometric Methods* 11(1).
- Franklin, Schneeweiss, Polinski & Rassen (2014). Plasmode simulation for the evaluation of pharmacoepidemiologic methods. *CSDA* 72.
- Marra & Wood (2012). Coverage properties of confidence intervals for GAM components. *Scand. J. Statistics* 39(1).
- Eilers & Marx (1996). Flexible smoothing with B-splines and penalties. *Statistical Science* 11(2).

[MIT licence](https://github.com/raz1470/continuous-dr-learner/blob/main/LICENSE).
