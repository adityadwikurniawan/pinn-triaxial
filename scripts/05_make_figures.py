"""Step 5: figure panels -> results/figures/*.png (400 dpi, Times New Roman)

Needs results/experiments_raw.csv (step 2) and results/curves.pkl (step 3).
Usage:  python scripts/05_make_figures.py [--quick]
"""
import argparse
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.ticker import AutoMinorLocator  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinn_triaxial.data import load_processed, read_raw  # noqa: E402
from pinn_triaxial.models import dc, mdc, mdc_tangent  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
sfx = "_quick" if args.quick else ""
RES = ROOT / "results"
OUT = RES / f"figures{sfx}"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
    "axes.titleweight": "normal", "axes.titlelocation": "center",
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.5,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
FS = (2.95, 2.4)   # one panel, inches
COL = {"PINN": "#c0392b", "MLP": "#1f6fb4", "MDC-LS": "#2e8b57", "DC-LS": "#8e6bbf", "Poly3": "#6e6e6e"}
NAME = {"PINN": "PINN", "MLP": "Data-only MLP", "MDC-LS": "MDC model (LS)",
        "DC-LS": "DC hyperbola (LS)", "Poly3": "Cubic polynomial"}


def finish(ax, legend=True):
    """Full black frame, ticks crossing the left and bottom axes, boxed legend upper left."""
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.8)
        s.set_color("black")
    if ax.get_xscale() == "linear":
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="both", direction="inout", top=False, right=False, bottom=True, left=True)
    ax.tick_params(which="major", length=5, width=0.8)
    ax.tick_params(which="minor", length=3, width=0.6)
    if legend and ax.get_legend_handles_labels()[0]:
        lg = ax.legend(loc="upper left", frameon=True, edgecolor="black", fancybox=False, framealpha=1,
                       borderpad=0.3, labelspacing=0.2, handlelength=1.5, handletextpad=0.4,
                       borderaxespad=0.4, markerscale=0.8)
        lg.get_frame().set_linewidth(0.6)


def save(fig, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ data and runs
raw = read_raw()
use, _ = load_processed()
EPS, Q = use.Strain.values, use.q_kPa.values
ex = pd.read_csv(RES / f"experiments_raw{sfx}.csv")
CV = pickle.load(open(RES / f"curves{sfx}.pkl", "rb"))
G, runs = CV["GRID"], CV["runs"]
gp = G * 100


def sel(case, model):
    return [r for r in runs if r["case"] == case and r["model"] == model]


fullP, fullM = sel("full", "PINN"), sel("full", "MLP")
qP = np.array([r["qg"] for r in fullP])
qM = np.array([r["qg"] for r in fullM])
tP = np.array([r["tg"] for r in fullP])
tM = np.array([r["tg"] for r in fullM])
fitP = np.array([r["qfit"] for r in fullP]).mean(0)
mdc_p, _ = curve_fit(mdc, EPS, Q, p0=[75, 1e-4, 0.05, 0.04], maxfev=20000)
dc_p, _ = curve_fit(dc, EPS, Q, p0=[75, 1e-4, 0.05], maxfev=20000)
res = Q - fitP
step = 1 / use.Area_mm2.values * 1000          # one 1-N load step in kPa
ip = int(np.argmax(Q))
qp, ep = Q[ip], EPS[ip]
cu = qp / 2

# ------------------------------------------------------------------ Fig. 1 architecture
fig, ax = plt.subplots(figsize=(6.3, 3.9))
ax.set_xlim(0, 100)
ax.set_ylim(0, 62)
ax.axis("off")


def box(x, y, w, h, txt, fc, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                fc=fc, ec="black", lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)


def box2(x, y, w, h, top, bottom, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                fc=fc, ec="black", lw=0.8))
    ax.text(x + w / 2, y + h * 0.66, top, ha="center", va="center", fontsize=8)
    ax.text(x + w / 2, y + h * 0.24, bottom, ha="center", va="center", fontsize=8)


def arr(x1, y1, x2, y2, c="black", lw=0.9):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=lw,
                                 color=c, shrinkA=0, shrinkB=0))


ax.text(11, 60, "Triaxial specimen", ha="center", va="center", fontsize=9, fontweight="bold")
ax.add_patch(Rectangle((6, 24), 10, 24, fc="#d9c7a7", ec="#5a4a2a", lw=0.9))
ax.add_patch(Ellipse((11, 48), 10, 2.4, fc="#e8dcc4", ec="#5a4a2a", lw=0.9))
ax.add_patch(Ellipse((11, 24), 10, 2.4, fc="#d9c7a7", ec="#5a4a2a", lw=0.9))
ax.add_patch(Rectangle((5, 49.3), 12, 1.6, fc="#888", ec="#444"))
ax.add_patch(Rectangle((5, 21.1), 12, 1.6, fc="#888", ec="#444"))
arr(11, 56.5, 11, 51.3)
ax.text(12.5, 54.5, "P, σ$_1$", fontsize=8, va="center")
for yy in (29, 36, 43):
    arr(0.8, yy, 5.6, yy, "#1f6fb4")
    arr(21.2, yy, 16.4, yy, "#1f6fb4")
ax.text(19, 46.5, "σ$_3$", fontsize=8, color="#1f6fb4", va="center", ha="center")
ax.text(11, 17, "D$_0$ = 38 mm,  L$_0$ = 76 mm", ha="center", va="center", fontsize=7.5)
ax.text(11, 10.5, r"$\varepsilon=\dfrac{\Delta L}{L_0}$,   $A=\dfrac{A_0}{1-\varepsilon}$",
        ha="center", va="center", fontsize=8)
ax.text(11, 3.5, r"$q=\dfrac{P}{A}=\sigma_1-\sigma_3$", ha="center", va="center", fontsize=8)
ax.text(42, 60, "Neural network", ha="center", va="center", fontsize=9, fontweight="bold")
ax.text(42, 55.5, "3 hidden layers × 32 neurons (tanh)", ha="center", va="center", fontsize=7.5)
xs, ny, pos = [29, 37, 45, 53], [1, 5, 5, 2], []
for xi, n in zip(xs, ny):
    ys = [36] if n == 1 else ([40, 32] if n == 2 else list(np.linspace(36 - (n - 1) * 3.6, 36 + (n - 1) * 3.6, n)))
    pos.append([(xi, y) for y in ys])
for L1, L2 in zip(pos[:-1], pos[1:]):
    for p1 in L1:
        for p2 in L2:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", lw=0.35, zorder=1)
for L, c in zip(pos, ["#f2c14e", "#9ecae1", "#9ecae1", "#a1d99b"]):
    for (x, y) in L:
        ax.add_patch(Circle((x, y), 1.4, fc=c, ec="black", lw=0.6, zorder=2))
arr(22.5, 36, 27.4, 36)
ax.text(29, 31.5, "ε", ha="center", va="center", fontsize=9)
ax.text(29, 19, "Input", ha="center", va="center", fontsize=7.5)
ax.text(41, 19, "Hidden layers", ha="center", va="center", fontsize=7.5)
ax.text(53, 19, "Outputs", ha="center", va="center", fontsize=7.5)
ax.text(56, 40, r"$\hat{q}$", fontsize=9, va="center", ha="left")
ax.text(56, 32, r"$\hat{P}$", fontsize=9, va="center", ha="left")
ax.plot([59.5, 60.5, 60.5, 59.5], [43, 43, 29, 29], color="black", lw=0.8)
ax.plot([60.5, 62.5], [36, 36], color="black", lw=0.8)
ax.plot([62.5, 62.5], [21.5, 52], color="black", lw=0.8)
box2(66, 47, 33, 10, r"$L_{data}$: misfit of $\hat{q}$ and $\hat{P}$", "with measured q and P", "#fde0dd")
box2(66, 31, 33, 13, r"$L_{const}$: $\dfrac{d\hat{q}}{d\varepsilon}-g(\varepsilon;\,a,b,c)$",
     "MDC tangent, automatic differentiation", "#deebf7")
box2(66, 15, 33, 13, r"$L_{eq}$: $\hat{q}-\dfrac{\hat{P}(1-\varepsilon)}{A_0}$",
     "equilibrium + area correction", "#e5f5e0")
arr(62.5, 52, 65.6, 52)
arr(62.5, 37.5, 65.6, 37.5)
arr(62.5, 21.5, 65.6, 21.5)
box(28, 2, 71, 8, r"$L=L_{data}+\lambda L_{const}+\lambda_{eq}L_{eq}$   →   Adam   →   θ, a, b, c   →   "
    r"$E_i$, $q_p$, $\varepsilon_p$, $c_u$", "#fff2cc")
arr(82.5, 14.6, 82.5, 10.4)
fig.tight_layout(pad=0.2)
fig.savefig(OUT / "Fig1_PINN_architecture.png")
plt.close(fig)
print("saved Fig1_PINN_architecture")

# ------------------------------------------------------------------ Fig. 2 test data
r = raw.dropna()
s = r[r.Strain == 0]
fig, ax = plt.subplots(figsize=FS)
ax.plot(r.Disp_mm, r.Load_N, "o", ms=2.4, color="#222", label="Recorded")
ax.plot(s.Disp_mm, s.Load_N, "o", ms=3.4, mfc="none", color="#d1495b", mew=0.9, label="Seating (ε = 0, excluded)")
ax.set(xlabel="Axial displacement (mm)", ylabel="Axial load (N)", xlim=(-2, 16), ylim=(70, 140),
       title="Load–displacement record")
finish(ax)
save(fig, "Fig2a_load_displacement")

fig, ax = plt.subplots(figsize=FS)
ax.plot(EPS * 100, use.q_uncorr_kPa, "-", color="#8c8c8c", lw=1.2, label="Uncorrected area")
ax.plot(EPS * 100, Q, "o", ms=2.4, color="#222", label="Area-corrected (used)")
ax.plot(ep * 100, qp, "v", ms=6, color="#1f6fb4", ls="none", zorder=5,
        label=f"Peak: {qp:.1f} kPa at ε = {ep * 100:.1f} %")
ax.axvline(15, color="#555", lw=0.8, ls="--", label="ε = 15 % criterion")
ax.set(xlabel="Axial strain, ε (%)", ylabel="Deviator stress, q (kPa)", xlim=(0, 20), ylim=(80, 128),
       title="Deviator stress–strain curve")
finish(ax)
save(fig, "Fig2b_stress_strain")

fig, ax = plt.subplots(figsize=FS)
th = np.linspace(0, np.pi, 300)
R = qp / 2
ax.plot(R + R * np.cos(th), R * np.sin(th), color="#1f6fb4", lw=1.4, label="Mohr circle at peak")
ax.axhline(cu, color="#d17a00", lw=1.2, ls="--", label=f"$c_u$ = {cu:.1f} kPa ($\\phi_u$ = 0)")
ax.set(xlabel="Normal stress, σ − σ$_3$ (kPa)", ylabel="Shear stress, τ (kPa)", xlim=(-5, 100), ylim=(0, 75),
       title="Mohr circle (total stress)")
ax.set_aspect("equal", adjustable="box")
finish(ax)
save(fig, "Fig2c_mohr_circle")

fig, ax = plt.subplots(figsize=FS)
ax.plot(Q / 2, Q / 2, "o", ms=2.4, color="#222", label="Measured stress path")
ax.plot([0, 80], [0, 80], color="#999", lw=0.8, ls=":", label="45° line")
ax.axhline(cu, color="#d17a00", lw=1.2, ls="--", label=f"$c_u$ = {cu:.1f} kPa")
ax.set(xlabel="s − σ$_3$ (kPa)", ylabel="t = q/2 (kPa)", xlim=(0, 80), ylim=(0, 80), title="Total stress path")
finish(ax)
save(fig, "Fig2d_stress_path")

# ------------------------------------------------------------------ Fig. 3 full-record fit
fig, ax = plt.subplots(figsize=FS)
ax.plot(EPS * 100, Q, "o", ms=2.2, color="#222", label="Measured", zorder=3)
for qq, m in [(qM, "MLP"), (qP, "PINN")]:
    ax.fill_between(gp, qq.min(0), qq.max(0), color=COL[m], alpha=0.25, lw=0)
    ax.plot(gp, qq.mean(0), color=COL[m], lw=1.5 if m == "PINN" else 1.0, label=NAME[m])
ax.plot(gp, mdc(G, *mdc_p), color=COL["MDC-LS"], lw=1.1, ls="--", label=NAME["MDC-LS"])
ax.plot(gp, dc(G, *dc_p), color=COL["DC-LS"], lw=1.1, ls=":", label=NAME["DC-LS"])
ax.set(xlim=(0, 20), ylim=(80, 110), xlabel="Axial strain, ε (%)", ylabel="Deviator stress, q (kPa)",
       title="Fit to the full record")
finish(ax)
save(fig, "Fig3a_full_fit")

fig, ax = plt.subplots(figsize=FS)
for tt, m in [(tM, "MLP"), (tP, "PINN")]:
    tt = tt / 100
    ax.fill_between(gp, tt.min(0), tt.max(0), color=COL[m], alpha=0.25, lw=0)
    ax.plot(gp, tt.mean(0), color=COL[m], lw=1.5 if m == "PINN" else 1.0, label=NAME[m])
ax.plot(gp[1:], mdc_tangent(G[1:], *mdc_p[1:]) / 100, color=COL["MDC-LS"], lw=1.1, ls="--",
        label="MDC model (LS), analytical")
ax.axhline(0, color="#999", lw=0.6)
ax.set(xlim=(0, 20), ylim=(-2, 8), xlabel="Axial strain, ε (%)", ylabel="dq/dε (kPa per 1 % strain)",
       title="Tangent stiffness")
finish(ax)
save(fig, "Fig3b_tangent")

fig, ax = plt.subplots(figsize=FS)
ax.axhline(0, color="#999", lw=0.6)
ax.plot(EPS * 100, res, "o", ms=2.4, color=COL["PINN"], label="PINN residual")
ax.plot(EPS * 100, step, "--", color="#555", lw=0.8, label="± 1 N load-cell step")
ax.plot(EPS * 100, -step, "--", color="#555", lw=0.8)
ax.set(xlim=(0, 20), ylim=(-3, 4.5), xlabel="Axial strain, ε (%)", ylabel="Residual, q − q̂ (kPa)",
       title="PINN residuals")
finish(ax)
save(fig, "Fig3c_residuals")

# ------------------------------------------------------------------ Fig. 4 extrapolation
for cut, name in [(0.06, "Fig4a_extrapolation_6pct"), (0.10, "Fig4b_extrapolation_10pct")]:
    fig, ax = plt.subplots(figsize=FS)
    tr, key, tag = EPS <= cut, f"cut{cut:.2f}", f"eps<={cut:.2f}"
    ax.plot(EPS[tr] * 100, Q[tr], "o", ms=2.2, color="#222", zorder=3, label="Training records")
    ax.plot(EPS[~tr] * 100, Q[~tr], "o", ms=2.4, mfc="none", color="#222", mew=0.7, zorder=3, label="Test records")
    for m in ["MLP", "PINN"]:
        qq = np.array([r_["qg"] for r_ in sel(key, m)])
        rm = ex[(ex.exp == "E2") & (ex.tag == tag) & (ex.model == m)].RMSE.mean()
        ax.fill_between(gp, qq.min(0), qq.max(0), color=COL[m], alpha=0.25, lw=0)
        ax.plot(gp, qq.mean(0), color=COL[m], lw=1.5 if m == "PINN" else 1.0, label=f"{NAME[m]} ({rm:.2f})")
    pph, _ = curve_fit(mdc, EPS[tr], Q[tr], p0=[Q[tr].min(), 2e-3, 0.03, 0.0], maxfev=50000)
    rm = ex[(ex.exp == "E2") & (ex.tag == tag) & (ex.model == "MDC-LS")].RMSE.mean()
    ax.plot(gp, mdc(G, *pph), color=COL["MDC-LS"], lw=1.1, ls="--", label=f"MDC model, LS ({rm:.2f})")
    ax.axvline(cut * 100, color="black", lw=0.9, ls=(0, (4, 2)), label=f"Training limit (ε = {int(cut * 100)} %)")
    ax.set(xlim=(0, 20), ylim=(80, 120), xlabel="Axial strain, ε (%)", ylabel="Deviator stress, q (kPa)",
           title=f"Trained on ε ≤ {int(cut * 100)} %, tested beyond")
    finish(ax)
    save(fig, name)

# ------------------------------------------------------------------ Fig. 5 robustness
off = {"PINN": -0.6, "MLP": -0.2, "MDC-LS": 0.2, "Poly3": 0.6}
e3 = ex[ex.exp == "E3"].copy()
e3["n"] = e3.tag.astype(int)
e4 = pd.concat([ex[(ex.exp == "E1") & (ex.seed < 5)].assign(noise=0.0), ex[ex.exp == "E4"]])
for d_all, xcol, name, title, xl, xt, sc in [
        (e3, "n", "Fig5a_sparsity", "Data sparsity", "Training records, n", [8, 12, 20, 30, 40], 1),
        (e4, "noise", "Fig5b_noise", "Measurement noise", "Noise SD added to q (kPa)", [0, 1, 2, 3], 0.1)]:
    fig, ax = plt.subplots(figsize=FS)
    for m in ["PINN", "MLP", "MDC-LS", "Poly3"]:
        d = d_all[d_all.model == m]
        if d.empty:
            continue
        mm = d.groupby(xcol).RMSE.mean()
        ax.scatter(d[xcol] + off[m] * sc, d.RMSE, s=5, color=COL[m], alpha=0.35, lw=0)
        ax.plot(mm.index, mm.values, "-o", ms=2.8, color=COL[m], lw=1.5 if m == "PINN" else 1.0, label=NAME[m])
    ax.set(xlabel=xl, ylabel="Test RMSE (kPa)", ylim=(0.5, 5), xticks=xt, title=title)
    finish(ax)
    save(fig, name)

fig, ax = plt.subplots(figsize=FS)
for tag, mk, ls, lab in [("eps<=0.06", "o", "-", "ε ≤ 6 %"), ("eps<=0.10", "s", "--", "ε ≤ 10 %")]:
    d0 = ex[(ex.exp == "E2") & (ex.tag == tag)]
    rows = [(0.001, v) for v in d0[d0.model == "MLP"].RMSE] + [(1.0, v) for v in d0[d0.model == "PINN"].RMSE]
    d5 = ex[(ex.exp == "E5") & (ex.tag == tag)]
    rows += list(zip(d5.lam, d5.RMSE))
    if not rows:
        continue
    dd = pd.DataFrame(rows, columns=["lam", "RMSE"])
    mm = dd.groupby("lam").RMSE.mean()
    ax.scatter(dd.lam, dd.RMSE, s=5, color=COL["PINN"], alpha=0.35, lw=0, marker=mk)
    ax.plot(mm.index, mm.values, ls, marker=mk, ms=2.8, color=COL["PINN"], lw=1.2, label=f"PINN, trained on {lab}")
    ax.axhline(d0[d0.model == "MDC-LS"].RMSE.mean(), color=COL["MDC-LS"], lw=1.0, ls=ls,
               label=f"MDC model (LS), {lab}")
ax.set_xscale("log")
ax.set_xticks([0.001, 0.01, 0.1, 1, 10])
ax.set_xticklabels(["0", "0.01", "0.1", "1", "10"])
ax.set(xlabel="Constitutive loss weight, λ", ylabel="Extrapolation RMSE (kPa)", ylim=(0.5, 5), title="Physics weight")
finish(ax)
save(fig, "Fig5c_lambda")
