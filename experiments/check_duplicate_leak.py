"""Why bootstrap_curves half-samples: duplicated rows blow up the weights.

Cross-fits the default nuisance models (as bootstrap_curves did in 0.1.0, duplicates of a row kept in
one outer fold) on the original rows, a with-replacement resample and a half-sample, and records
the 99th percentile and the maximum of the weights varpi / pi.
Usage: python experiments/check_duplicate_leak.py   (writes results/duplicate_leak.json, ~5 min)"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.simplefilter("ignore")
from drcurves.models import default_model  # noqa: E402
from drcurves.nuisance import GPS, cross_fit_nuisances  # noqa: E402
from drcurves.simulate import sim_nonlinear  # noqa: E402

out = []
for seed in range(3):
    X, A, Y, _ = sim_nonlinear(n=2000, curve="inverted_u_centred", seed=seed)
    rng = np.random.default_rng(seed)
    for label, idx, fg in [("original", np.arange(2000), None),
                           ("resample", (r := rng.integers(0, 2000, 2000)), r),
                           ("half", np.sort(rng.choice(2000, 1000, replace=False)), None)]:
        nu = cross_fit_nuisances(X[idx], A[idx], Y[idx], default_model(), GPS(), fold_groups=fg)
        w = nu.varpi / nu.pi
        rec = {"seed": seed, "sample": label, "p99": float(np.quantile(w, 0.99)), "max": float(w.max())}
        out.append(rec)
        print(rec, flush=True)
(ROOT / "results" / "duplicate_leak.json").write_text(json.dumps(out, indent=1))
