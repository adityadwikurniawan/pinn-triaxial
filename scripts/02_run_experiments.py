"""Step 2: experiments E1-E5 -> results/experiments_raw.csv

E1  random 70/30 split, 10 seeds
E2  extrapolation: train on eps <= 6 % or <= 10 %, test beyond (5 seeds)
E3  sparsity: n = 8, 12, 20, 30, 40 random training records (5 splits)
E4  Gaussian noise of SD 1, 2, 3 kPa added to training q (5 splits)
E5  constitutive weight lambda = 0.01, 0.1, 10 in the E2 setting (PINN only, 5 seeds)

Every job trains the PINN and the data-only MLP; except in E5 the DC-LS, MDC-LS and cubic
polynomial baselines are fitted to the same training records.

Usage:  python scripts/02_run_experiments.py [--workers N] [--quick]
--quick runs a few jobs with 300 iterations to check that everything works (minutes).
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinn_triaxial.data import arrays  # noqa: E402
from pinn_triaxial.models import A0, fit_ls, metrics, predict, train  # noqa: E402

EPS, Q, P = arrays()
GRID = np.linspace(EPS.min(), EPS.max(), 400)
ITERS = dict(iters=3000, warm=1000)


def _init(iters):
    ITERS.update(iters)


def geo(f):
    """Peak stress, strain at peak and q at 15 % strain of a fitted curve."""
    g = f(GRID)
    i = int(np.argmax(g))
    return dict(qp=float(g[i]), epsp=float(GRID[i]), q15=float(np.interp(0.15, GRID, g)))


def job(spec):
    tr, te = np.array(spec["tr"]), np.array(spec["te"])
    seed, lam, noise = spec["seed"], spec["lam"], spec["noise"]
    rng = np.random.default_rng(1000 + seed)
    qtr = Q[tr] + (rng.normal(0, noise, len(tr)) if noise > 0 else 0)
    Ptr = P[tr] + (qtr - Q[tr]) * A0 / 1000 / (1 - EPS[tr])     # load consistent with noisy q
    base = dict(exp=spec["exp"], tag=spec["tag"], seed=seed, noise=noise, ntr=len(tr))
    out = []
    for model, (l, le) in {"PINN": (lam, 1.0), "MLP": (0.0, 0.0)}.items():
        if model == "MLP" and spec.get("pinn_only"):
            continue
        net, phys, _ = train(EPS[tr], qtr, Ptr, lam=l, lam_eq=le, seed=seed, **ITERS)
        f = lambda x, net=net: predict(net, x)[0]  # noqa: E731
        r = dict(base, lam=lam, model=model, **metrics(Q[te], f(EPS[te])), **geo(f))
        if phys:
            r.update(phys)
        out.append(r)
    if not spec.get("pinn_only"):
        for k in ["MDC-LS", "DC-LS", "Poly3"]:
            f, _ = fit_ls(k, EPS[tr], qtr)
            if f is None:
                continue
            out.append(dict(base, lam=np.nan, model=k, **metrics(Q[te], f(EPS[te])), **geo(f)))
    return out


def specs():
    n = len(EPS)
    idx = np.arange(n)
    s = []
    for seed in range(10):                                   # E1
        p = np.random.default_rng(seed).permutation(n)
        k = int(0.7 * n)
        s.append(dict(exp="E1", tag="70/30", seed=seed, lam=1.0, noise=0,
                      tr=sorted(p[:k].tolist()), te=sorted(p[k:].tolist())))
    for cut in [0.06, 0.10]:                                 # E2 and E5
        tr, te = idx[EPS <= cut].tolist(), idx[EPS > cut].tolist()
        for seed in range(5):
            s.append(dict(exp="E2", tag=f"eps<={cut:.2f}", seed=seed, lam=1.0, noise=0, tr=tr, te=te))
        for lam in [0.01, 0.1, 10.0]:
            for seed in range(5):
                s.append(dict(exp="E5", tag=f"eps<={cut:.2f}", seed=seed, lam=lam, noise=0,
                              tr=tr, te=te, pinn_only=True))
    for m in [8, 12, 20, 30, 40]:                            # E3
        for seed in range(5):
            p = np.random.default_rng(100 + seed).permutation(n)
            s.append(dict(exp="E3", tag=str(m), seed=seed, lam=1.0, noise=0,
                          tr=sorted(p[:m].tolist()), te=sorted(p[m:].tolist())))
    for nz in [1.0, 2.0, 3.0]:                               # E4 (noise 0 = E1 seeds 0-4)
        for seed in range(5):
            p = np.random.default_rng(seed).permutation(n)
            k = int(0.7 * n)
            s.append(dict(exp="E4", tag=f"{nz}", seed=seed, lam=1.0, noise=nz,
                          tr=sorted(p[:k].tolist()), te=sorted(p[k:].tolist())))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="smoke test: few jobs, 300 iterations")
    args = ap.parse_args()
    jobs = specs()
    out_csv = ROOT / "results" / "experiments_raw.csv"
    if args.quick:
        ITERS.update(iters=300, warm=100)
        jobs = [jobs[0], jobs[10], jobs[-1]]
        out_csv = ROOT / "results" / "experiments_raw_quick.csv"
    print("jobs:", len(jobs), flush=True)
    res = []
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(dict(ITERS),)) as pool:
        for i, o in enumerate(pool.map(job, jobs)):
            res += o
            if i % 10 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    cols = ["exp", "tag", "seed", "lam", "noise", "model", "ntr", "RMSE", "MAE", "R2", "MAPE",
            "qp", "epsp", "q15", "a", "b", "c"]
    pd.DataFrame(res).reindex(columns=cols).to_csv(out_csv, index=False)
    print("written", out_csv)
