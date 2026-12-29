"""Step 4: summary tables -> results/tables/*.csv

Needs results/experiments_raw.csv (step 2) and results/curves.pkl (step 3).
Usage:  python scripts/04_make_tables.py [--quick]
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinn_triaxial.data import arrays  # noqa: E402
from pinn_triaxial.models import dc, mdc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
sfx = "_quick" if args.quick else ""
RES = ROOT / "results"
TAB = RES / f"tables{sfx}"
TAB.mkdir(exist_ok=True)

EPS, Q, P = arrays()
ex = pd.read_csv(RES / f"experiments_raw{sfx}.csv")
CV = pickle.load(open(RES / f"curves{sfx}.pkl", "rb"))
G, runs = CV["GRID"], CV["runs"]


def sel(case, model):
    return [r for r in runs if r["case"] == case and r["model"] == model]


def met(y, yh):
    return dict(RMSE=float(np.sqrt(np.mean((y - yh) ** 2))),
                R2=float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)),
                MAE=float(np.mean(np.abs(y - yh))))


# 1. experiment summary (mean over seeds / splits)
summ = ex.groupby(["exp", "tag", "model"]).agg(
    n_runs=("seed", "count"), RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
    MAE_mean=("MAE", "mean"), R2_mean=("R2", "mean"), qp_pred=("qp", "mean"),
    eps_p_pred=("epsp", "mean"), q15_pred=("q15", "mean")).reset_index()
summ.to_csv(TAB / "experiment_summary.csv", index=False)

# 2. lambda sensitivity (lambda = 0 is the data-only MLP, lambda = 1 the E2 PINN)
rows = []
for tag in ["eps<=0.06", "eps<=0.10"]:
    d0 = ex[(ex.exp == "E2") & (ex.tag == tag)]
    rows.append((tag, 0.0, d0[d0.model == "MLP"].RMSE.mean(), d0[d0.model == "MLP"].RMSE.std()))
    for lam in [0.01, 0.1]:
        d = ex[(ex.exp == "E5") & (ex.tag == tag) & (ex.lam == lam)]
        rows.append((tag, lam, d.RMSE.mean(), d.RMSE.std()))
    rows.append((tag, 1.0, d0[d0.model == "PINN"].RMSE.mean(), d0[d0.model == "PINN"].RMSE.std()))
    d = ex[(ex.exp == "E5") & (ex.tag == tag) & (ex.lam == 10.0)]
    rows.append((tag, 10.0, d.RMSE.mean(), d.RMSE.std()))
pd.DataFrame(rows, columns=["train_range", "lambda", "RMSE_mean", "RMSE_sd"]).to_csv(
    TAB / "lambda_sensitivity.csv", index=False)

# 3. fit to the full record
fullP, fullM = sel("full", "PINN"), sel("full", "MLP")
qP = np.array([r["qg"] for r in fullP])
qM = np.array([r["qg"] for r in fullM])
tP = np.array([r["tg"] for r in fullP])
tM = np.array([r["tg"] for r in fullM])
fitP = np.array([r["qfit"] for r in fullP]).mean(0)
fitM = np.array([r["qfit"] for r in fullM]).mean(0)
mdc_p, _ = curve_fit(mdc, EPS, Q, p0=[75, 1e-4, 0.05, 0.04], maxfev=20000)
dc_p, _ = curve_fit(dc, EPS, Q, p0=[75, 1e-4, 0.05], maxfev=20000)
pc3 = np.polyfit(EPS, Q, 3)
ins = {"PINN": met(Q, fitP), "MLP": met(Q, fitM), "MDC-LS": met(Q, mdc(EPS, *mdc_p)),
       "DC-LS": met(Q, dc(EPS, *dc_p)), "Poly3": met(Q, np.polyval(pc3, EPS))}
pd.DataFrame(ins).T.reset_index().rename(columns={"index": "model"}).to_csv(
    TAB / "full_record_fit.csv", index=False)

# 4. PINN-identified MDC parameters and derived quantities, per seed
m = (G >= EPS.min()) & (G <= EPS.max())
ident = []
for s, r in enumerate(fullP):
    a, b, c = r["phys"]["a"], r["phys"]["b"], r["phys"]["c"]
    gq = r["qg"]
    i = int(np.argmax(np.where(m, gq, -1e9)))
    ident.append(dict(seed=s, a=a, b=b, c=c, Ei=1 / a,
                      eps_p_abc=a / (b - 2 * c) if b > 2 * c else np.nan,
                      q_p=gq[i], eps_p=G[i], q15=np.interp(0.15, G, gq),
                      q0=np.interp(EPS.min(), G, gq)))
pd.DataFrame(ident).to_csv(TAB / "pinn_identified_parameters.csv", index=False)

# 5. curves
pd.DataFrame({"strain": G, "PINN_mean": qP.mean(0), "PINN_min": qP.min(0), "PINN_max": qP.max(0),
              "MLP_mean": qM.mean(0), "MLP_min": qM.min(0), "MLP_max": qM.max(0),
              "MDC_LS": mdc(G, *mdc_p), "DC_LS": dc(G, *dc_p),
              "PINN_tangent_mean": tP.mean(0), "MLP_tangent_mean": tM.mean(0)}).to_csv(
    TAB / "full_record_curves.csv", index=False)
ext = []
for cut in [0.06, 0.10]:
    key, tr = f"cut{cut:.2f}", EPS <= cut
    p, _ = curve_fit(mdc, EPS[tr], Q[tr], p0=[Q[tr].min(), 2e-3, 0.03, 0.0], maxfev=50000)
    ext.append(pd.DataFrame({"train_range": f"eps<={cut:.2f}", "strain": G,
                             "PINN_mean": np.mean([r["qg"] for r in sel(key, "PINN")], 0),
                             "MLP_mean": np.mean([r["qg"] for r in sel(key, "MLP")], 0),
                             "MDC_LS": mdc(G, *p)}))
pd.concat(ext).to_csv(TAB / "extrapolation_curves.csv", index=False)

# 6. loss history of the first full-record PINN
pd.DataFrame(fullP[0]["hist"], columns=["iteration", "L_data", "L_const", "L_eq", "L_total"]).to_csv(
    TAB / "pinn_loss_history_seed0.csv", index=False)

print(summ.round(3).to_string(index=False))
print("written", TAB)
