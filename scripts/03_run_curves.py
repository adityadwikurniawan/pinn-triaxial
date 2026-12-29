"""Step 3: curves for the figures -> results/curves.pkl

full     PINN and data-only MLP trained on all 79 records, 10 seeds each
cut0.06  trained on eps <= 6 %, 5 seeds each
cut0.10  trained on eps <= 10 %, 5 seeds each

For every run: q, P and dq/deps on a grid of 401 strains (0-20 %), the fit at the records,
the identified MDC parameters (PINN) and the loss history.

Usage:  python scripts/03_run_curves.py [--workers N] [--quick]
"""
import argparse
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinn_triaxial.data import arrays  # noqa: E402
from pinn_triaxial.models import predict, tangent, train  # noqa: E402

EPS, Q, P = arrays()
GRID = np.linspace(0.0, 0.20, 401)
ITERS = dict(iters=3000, warm=1000)


def _init(iters):
    ITERS.update(iters)


def job(spec):
    tr = np.array(spec["tr"])
    l, le = (1.0, 1.0) if spec["model"] == "PINN" else (0.0, 0.0)
    net, phys, hist = train(EPS[tr], Q[tr], P[tr], lam=l, lam_eq=le, seed=spec["seed"], **ITERS)
    qg, Pg = predict(net, GRID)
    return dict(spec, qg=qg, Pg=Pg, tg=tangent(net, GRID), phys=phys, hist=hist,
                qfit=predict(net, EPS)[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    idx = np.arange(len(EPS))
    specs = [dict(case="full", model=m, seed=s, tr=idx.tolist())
             for s in range(10) for m in ["PINN", "MLP"]]
    for cut in [0.06, 0.10]:
        tr = idx[EPS <= cut].tolist()
        specs += [dict(case=f"cut{cut:.2f}", model=m, seed=s, tr=tr)
                  for s in range(5) for m in ["PINN", "MLP"]]
    out_pkl = ROOT / "results" / "curves.pkl"
    if args.quick:
        ITERS.update(iters=300, warm=100)
        specs = [sp for sp in specs if sp["seed"] < 2]
        out_pkl = ROOT / "results" / "curves_quick.pkl"
    print("runs:", len(specs), flush=True)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(dict(ITERS),)) as pool:
        runs = list(pool.map(job, specs))
    pickle.dump(dict(GRID=GRID, runs=runs), open(out_pkl, "wb"))
    print("written", out_pkl)
