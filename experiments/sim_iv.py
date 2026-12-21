"""IV (control function) with a continuous dose, for the article on instrumental variables.

An unmeasured confounder raises the dose (wait time) and lowers the outcome (CSAT); an instrument
(staffing shortfall) shifts the dose. Compares adjusting for X alone, design="iv" and 2SLS on one
example, then reruns both curves with a strong, medium and weak instrument and with a broken
exclusion restriction (5 seeds each).
Usage: python experiments/sim_iv.py   (writes results/sim_iv.json, ~20 min on 2 cores)"""
import json, sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "sim_iv.json"
import numpy as np
warnings.simplefilter("ignore")
from drcurves import fit_dose_response, iv_checks
from drcurves.simulate import sim_iv

def f(a):  # CSAT flat for short waits, then falling
    return -0.9 * np.log1p(np.exp(2.5 * a)) / 2.5
to_min = lambda a: 4 + 1.5 * a
out = {}

# main example
X, Z, A, Y, _ = sim_iv(n=4000, seed=1, curve=f)
g = np.linspace(*np.quantile(A, [0.05, 0.95]), 25)
t = f(g) - f(g).mean()
rows = []
fits = {"naive": fit_dose_response(X, A, Y), "iv": fit_dose_response(X, A, Y, z=Z)}
res = {}
for k, m in fits.items():
    est, lo, hi, _ = m.band(g, centre=True, simultaneous=False)
    res[k] = (est, lo, hi)
    out[k] = {"rmse": float(np.sqrt(np.mean((est - t) ** 2))),
              "cover": float(np.mean((lo <= t) & (t <= hi))),
              "ess": m.diagnostics()["weights"]["ess_share"]}
out["first_stage"] = fits["iv"].first_stage_
for i, a in enumerate(g):
    rows.append({"wait": round(float(to_min(a)), 2), "truth": round(float(t[i]), 3),
                 **{f"{k}_{s}": round(float(res[k][j][i]), 3) for k in res for j, s in enumerate(["est", "lo", "hi"])}})
out["curve_rows"] = rows
# 2SLS slope, linear controls, per minute
W = np.column_stack([np.ones(len(A)), X])
Ahat = np.column_stack([W, Z]) @ np.linalg.lstsq(np.column_stack([W, Z]), A, rcond=None)[0]
b = np.linalg.lstsq(np.column_stack([W, Ahat]), Y, rcond=None)[0][-1]
out["tsls_slope_per_min"] = float(b / 1.5)
ols = np.linalg.lstsq(np.column_stack([W, A]), Y, rcond=None)[0][-1]
out["ols_slope_per_min"] = float(ols / 1.5)
# true slopes per minute below and above 4 min (a=0)
out["true_slope_low"] = float((f(0) - f(-1.33)) / 2.0)      # 2 -> 4 min
out["true_slope_high"] = float((f(1.33) - f(0)) / 2.0)      # 4 -> 6 min
# checks
rng = np.random.default_rng(7)
prev = 0.5 * X[:, 0] + rng.normal(size=len(A))               # earlier CSAT: unrelated to staffing
c = iv_checks(X, Z, A, placebos={"previous_csat": prev, "tenure": rng.normal(size=len(A))})
out["checks"] = {"first_stage": c["first_stage"], "placebos": c["placebos"]}
# stress tests
scen = {"Strong instrument": {}, "Medium instrument": {"strength": 0.2},
        "Weak instrument": {"strength": 0.05}, "Exclusion broken": {"direct": 0.3}}
out["stress"] = []
for name, kw in scen.items():
    for seed in range(5):
        X, Z, A, Y, _ = sim_iv(n=3000, seed=100 + seed, curve=f, **kw)
        g = np.linspace(*np.quantile(A, [0.05, 0.95]), 25); t = f(g) - f(g).mean()
        rec = {"scenario": name, "seed": seed}
        for k, kwk in [("naive", {}), ("iv", {"z": Z})]:
            m = fit_dose_response(X, A, Y, **kwk)
            est, lo, hi, _ = m.band(g, centre=True, simultaneous=False)
            rec[f"{k}_rmse"] = float(np.sqrt(np.mean((est - t) ** 2)))
            rec[f"{k}_cover"] = float(np.mean((lo <= t) & (t <= hi)))
            if k == "iv":
                rec["F"] = m.first_stage_["f_stat"]; rec["ess"] = m.diagnostics()["weights"]["ess_share"]
        out["stress"].append(rec); print(rec, flush=True)
        json.dump(out, open(OUT, "w"), indent=1)
json.dump(out, open(OUT, "w"), indent=1)
print("done")
