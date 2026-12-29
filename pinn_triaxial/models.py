"""PINN, data-only MLP and least-squares baselines for one triaxial stress-strain record.

The PINN maps axial strain (eps) to deviator stress q and axial load P and is trained on

    L = L_data + lambda * L_const + lambda_eq * L_eq

L_data   misfit of q and P to the records (each scaled by a fixed stress/load scale)
L_const  residual between the network tangent dq/deps (automatic differentiation) and the
         tangent of the modified Duncan-Chang (MDC) model, whose parameters a, b, c are learnt
L_eq     residual of q - P (1 - eps) / A0 (axial equilibrium with constant-volume area correction)

MDC model (Teng, Zhou et al., 2023):  q = q0 + eps (a + c eps) / (a + b eps)^2
DC  model (Duncan & Chang, 1970):     q = q0 + eps / (a + b eps)
Derived quantities:                   E_i = 1 / a,   eps_p = a / (b - 2c)
"""
import numpy as np
import torch
from scipy.optimize import curve_fit

torch.set_num_threads(1)

# Specimen and scaling constants (from the data file: D0 = 38 mm, L0 = 76 mm)
A0 = 1134.115            # initial cross-sectional area, mm^2
ES = 0.20                # strain scale for the network input
QM, QS = 85.0, 10.0      # deviator stress offset / scale, kPa
PM, PS = 110.0, 15.0     # axial load offset / scale, N


class Net(torch.nn.Module):
    """Fully connected network: eps -> (q, P), tanh activations."""

    def __init__(self, h=32, L=3, out=2):
        super().__init__()
        layers, d = [], 1
        for _ in range(L):
            layers += [torch.nn.Linear(d, h), torch.nn.Tanh()]
            d = h
        layers += [torch.nn.Linear(d, out)]
        self.f = torch.nn.Sequential(*layers)

    def forward(self, e):
        return self.f(e / ES)


def mdc_tangent(e, a, b, c):
    """dq/deps of the MDC model: a [a + (2c - b) eps] / (a + b eps)^3."""
    return a * (a + (2 * c - b) * e) / (a + b * e) ** 3


def train(eps_tr, q_tr, P_tr, lam=1.0, lam_eq=1.0, seed=0, iters=3000, warm=1000,
          h=32, L=3, emax=0.20, nc=100):
    """Train a PINN (lam > 0) or a data-only MLP (lam = lam_eq = 0).

    The first `warm` iterations use the data loss only; the physics terms are switched on
    afterwards. Returns (net, identified MDC parameters or None, loss history).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(h, L)
    la = torch.nn.Parameter(torch.tensor(float(np.log(2e-3))))   # a = exp(la) > 0
    b = torch.nn.Parameter(torch.tensor(0.03))
    c = torch.nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": 3e-3},
                            {"params": [la, b, c], "lr": 1e-2}])
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, [int(iters * 0.6), int(iters * 0.85)], 0.3)
    et = torch.tensor(eps_tr, dtype=torch.float32)[:, None]
    qt = torch.tensor(q_tr, dtype=torch.float32)[:, None]
    Pt = torch.tensor(P_tr, dtype=torch.float32)[:, None]
    ec = torch.linspace(0, emax, nc)[:, None].requires_grad_(True)   # collocation points
    hist = []
    for it in range(iters):
        opt.zero_grad()
        o = net(et)
        qh = o[:, :1] * QS + QM
        Ph = o[:, 1:] * PS + PM
        Ld = torch.mean(((qh - qt) / QS) ** 2) + torch.mean(((Ph - Pt) / PS) ** 2)
        loss = Ld
        Lc = torch.zeros(())
        Le = torch.zeros(())
        if it >= warm and (lam > 0 or lam_eq > 0):
            oc = net(ec)
            qc = oc[:, :1] * QS + QM
            Pc = oc[:, 1:] * PS + PM
            if lam_eq > 0:
                Le = torch.mean(((qc - Pc * (1 - ec) / A0 * 1000) / QS) ** 2)
                loss = loss + lam_eq * Le
            if lam > 0:
                dq = torch.autograd.grad(qc.sum(), ec, create_graph=True)[0]
                Lc = torch.mean(((dq - mdc_tangent(ec, torch.exp(la), b, c)) * ES / QS) ** 2)
                loss = loss + lam * Lc
        loss.backward()
        opt.step()
        sch.step()
        if it % 50 == 0 or it == iters - 1:
            hist.append((it, Ld.item(), Lc.item(), Le.item(), loss.item()))
    phys = dict(a=torch.exp(la).item(), b=b.item(), c=c.item()) if lam > 0 else None
    return net, phys, hist


def predict(net, e):
    """Return (q, P) predicted at strains e."""
    with torch.no_grad():
        o = net(torch.tensor(np.asarray(e), dtype=torch.float32)[:, None]).numpy()
    return o[:, 0] * QS + QM, o[:, 1] * PS + PM


def tangent(net, e):
    """dq/deps of the network at strains e (automatic differentiation), kPa per unit strain."""
    et = torch.tensor(np.asarray(e), dtype=torch.float32)[:, None].requires_grad_(True)
    q = net(et)[:, :1] * QS + QM
    return torch.autograd.grad(q.sum(), et)[0].detach().numpy().ravel()


# ---------------------------------------------------------------- least-squares baselines
def dc(e, q0, a, b):
    """Duncan-Chang hyperbola."""
    return q0 + e / (a + b * e)


def mdc(e, q0, a, b, c):
    """Modified Duncan-Chang (strain-softening) model."""
    return q0 + e * (a + c * e) / (a + b * e) ** 2


def fit_ls(kind, e, q):
    """Fit a baseline by least squares; returns (callable, parameters) or (None, None)."""
    try:
        if kind == "MDC-LS":
            p, _ = curve_fit(mdc, e, q, p0=[q.min(), 2e-3, 0.03, 0.0], maxfev=50000)
            return (lambda x: mdc(np.asarray(x), *p)), p
        if kind == "DC-LS":
            p, _ = curve_fit(dc, e, q, p0=[q.min(), 2e-3, 0.05], maxfev=50000)
            return (lambda x: dc(np.asarray(x), *p)), p
        if kind == "Poly3":
            p = np.polyfit(e, q, 3)
            return (lambda x: np.polyval(p, np.asarray(x))), p
    except Exception:
        return None, None
    raise ValueError(kind)


def metrics(y, yh):
    y = np.asarray(y)
    yh = np.asarray(yh)
    return dict(RMSE=float(np.sqrt(np.mean((y - yh) ** 2))),
                MAE=float(np.mean(np.abs(y - yh))),
                R2=float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)),
                MAPE=float(100 * np.mean(np.abs((y - yh) / y))))
