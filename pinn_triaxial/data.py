"""Reading and preparing the Kaggle triaxial record."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "Triaxialdata.csv"
PROCESSED = ROOT / "data" / "processed"
COLUMNS = ["Time", "Disp_mm", "Load_N", "Strain", "Area_mm2", "q_Ncm2"]

A0 = 1134.115   # mm^2, the "Failure Area" column at zero strain
L0 = 76.0       # mm, back-calculated as displacement / strain
D0 = 38.0       # mm, sqrt(4 A0 / pi)


def read_raw(path=RAW_CSV):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Download Triaxialdata.csv from Kaggle "
            "(see data/README.md) and place it in the data/ folder.")
    raw = pd.read_csv(path)
    raw.columns = COLUMNS
    return raw


def prepare(raw):
    """Split the record into seating rows (strain = 0) and modelling rows (strain > 0).

    q (N/cm^2) is converted to kPa (x 10). The uncorrected stress uses the initial area A0.
    """
    rec = raw.dropna().copy()
    rec["t_s"] = pd.to_timedelta(rec.Time).dt.total_seconds()
    rec["q_kPa"] = rec.q_Ncm2 * 10
    seat = rec[rec.Strain == 0].copy()
    use = rec[rec.Strain > 0].copy()
    use["q_uncorr_kPa"] = use.Load_N / A0 * 1000
    return use, seat


def load_processed():
    """Return (use, seat) from data/processed, creating them if needed."""
    u, s = PROCESSED / "use.csv", PROCESSED / "seat.csv"
    if not (u.exists() and s.exists()):
        PROCESSED.mkdir(parents=True, exist_ok=True)
        use, seat = prepare(read_raw())
        use.to_csv(u, index=False)
        seat.to_csv(s, index=False)
    return pd.read_csv(u), pd.read_csv(s)


def arrays():
    """Strain, deviator stress (kPa) and load (N) of the modelling rows."""
    use, _ = load_processed()
    return use.Strain.values, use.q_kPa.values, use.Load_N.values


def summary(use, seat):
    eps, q = use.Strain.values, use.q_kPa.values
    ip = int(np.argmax(q))
    rate = np.polyfit(use.t_s, use.Disp_mm, 1)[0] * 60
    return dict(n_records=len(use) + len(seat), n_seating=len(seat), n_modelling=len(use),
                q_peak_kPa=float(q[ip]), eps_peak_pct=float(eps[ip] * 100),
                cu_kPa=float(q[ip] / 2), q_at_15pct_kPa=float(np.interp(0.15, eps, q)),
                q_end_kPa=float(q[-1]), eps_end_pct=float(eps[-1] * 100),
                disp_rate_mm_per_min=float(rate), strain_rate_pct_per_min=float(rate / L0 * 100),
                area_check_max_diff_mm2=float((use.Area_mm2 - A0 / (1 - use.Strain)).abs().max()))
