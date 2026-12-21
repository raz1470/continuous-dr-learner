"""Coverage of the half-sampling bootstrap (bootstrap_curves, scheme="half") against the analytic
bands, for design="iv" (medium and strong instrument) and the plain design. 30 replicates each,
n=2,000. Usage: python experiments/sim_bootstrap_half.py  (writes results/sim_bootstrap_half.json,
~90 min on 2 cores)"""
import json, sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "sim_bootstrap_half.json"
import numpy as np
warnings.simplefilter("ignore")
from drcurves import fit_dose_response, bootstrap_curves
from drcurves.simulate import sim_iv, sim_nonlinear
def f(a): return -0.9 * np.log1p(np.exp(2.5 * a)) / 2.5
cases = [("iv", 0.2, s) for s in range(3)] + [("iv", 0.6, s) for s in range(3)] + [("plain", None, s) for s in range(2)]
out = []
for kind, strength, seed in cases:
    if kind == "iv":
        X, Z, A, Y, _ = sim_iv(n=2000, seed=300 + seed, curve=f, strength=strength); truth = f
    else:
        X, A, Y, truth = sim_nonlinear(n=2000, curve="inverted_u_centred", seed=300 + seed); Z = None
    g = np.linspace(*np.quantile(A, [0.05, 0.95]), 25); t = truth(g) - truth(g).mean()
    m = fit_dose_response(X, A, Y, z=Z)
    e, lo, hi, _ = m.band(g, centre=True, simultaneous=False)
    b = bootstrap_curves(X, A, Y, None, None, g, z=Z, n_boot=30, centre=True, random_state=seed)[None]
    rec = {"kind": kind, "strength": strength, "seed": seed, "rmse": float(np.sqrt(np.mean((e - t) ** 2))),
           "boot_rmse": float(np.sqrt(np.mean((b["est"] - t) ** 2))),
           "analytic_cover": float(np.mean((lo <= t) & (t <= hi))), "analytic_hw": float(np.mean(hi - lo) / 2),
           "boot_cover": float(np.mean((b["lo"] <= t) & (t <= b["hi"]))), "boot_hw": float(np.mean(b["hi"] - b["lo"]) / 2)}
    out.append(rec); print(rec, flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
print("done")
