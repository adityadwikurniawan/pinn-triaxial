"""Step 1: read data/Triaxialdata.csv, split seating / modelling rows, print key test values."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinn_triaxial.data import PROCESSED, prepare, read_raw, summary  # noqa: E402

use, seat = prepare(read_raw())
PROCESSED.mkdir(parents=True, exist_ok=True)
use.to_csv(PROCESSED / "use.csv", index=False)
seat.to_csv(PROCESSED / "seat.csv", index=False)
s = summary(use, seat)
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "data_summary.json").write_text(json.dumps(s, indent=2))
for k, v in s.items():
    print(f"{k:28s} {v:.4g}" if isinstance(v, float) else f"{k:28s} {v}")
