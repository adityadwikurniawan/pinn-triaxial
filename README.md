# Physics-Informed Neural Network for Triaxial Stress–Strain Modelling and Undrained Strength Estimation

A physics-informed neural network (PINN) is trained on a single triaxial compression record to reproduce the deviator stress–strain curve, extrapolate beyond the training strain range, and identify the parameters of the modified Duncan–Chang (MDC) model, from which the initial tangent modulus *E*<sub>i</sub>, the peak strain *ε*<sub>p</sub>, the peak deviator stress *q*<sub>p</sub> and the undrained shear strength *c*<sub>u</sub> = *q*<sub>p</sub>/2 follow.

![PINN architecture](results/figures/Fig1_PINN_architecture.png)

## Method in brief

| Item | Setting |
|---|---|
| Network | input ε → 3 hidden layers × 32 neurons (tanh) → outputs *q̂*, *P̂* |
| Loss | *L* = *L*<sub>data</sub> + λ *L*<sub>const</sub> + λ<sub>eq</sub> *L*<sub>eq</sub> |
| *L*<sub>data</sub> | scaled misfit of *q̂* and *P̂* to the measured *q* and *P* |
| *L*<sub>const</sub> | residual between d*q̂*/dε (automatic differentiation) and the MDC tangent *g*(ε) = *a*[*a* + (2*c* − *b*)ε]/(*a* + *b*ε)³, with *a*, *b*, *c* learnable |
| *L*<sub>eq</sub> | residual of *q̂* − *P̂*(1 − ε)/*A*<sub>0</sub> (equilibrium with constant-volume area correction) |
| Collocation | 100 points on 0 ≤ ε ≤ 0.20 |
| Training | 1000 warm-up iterations (data loss only), 3000 iterations in total, Adam, learning rate 3×10⁻³ (network) and 10⁻² (*a*, *b*, *c*), λ = λ<sub>eq</sub> = 1 |
| Baselines | data-only MLP (same network, λ = λ<sub>eq</sub> = 0), Duncan–Chang hyperbola (DC-LS), MDC model (MDC-LS), cubic polynomial (Poly3) |

Experiments: **E1** random 70/30 split (10 seeds); **E2** extrapolation, trained on ε ≤ 6 % or ≤ 10 % (5 seeds); **E3** sparsity, *n* = 8–40 training records; **E4** Gaussian noise of 1–3 kPa added to *q*; **E5** sensitivity to λ = 0.01, 0.1, 10.

## Main results

Mean test RMSE of deviator stress (kPa), from `results/tables/experiment_summary.csv`:

| Experiment | PINN | Data-only MLP | MDC-LS | DC-LS | Poly3 |
|---|---|---|---|---|---|
| E1, random 70/30 | 0.87 | 0.86 | 0.87 | 1.98 | 0.90 |
| E2, trained on ε ≤ 6 % | 1.41 | 2.62 | 1.19 | 2.16 | 95.79 |
| E2, trained on ε ≤ 10 % | 1.91 | 2.22 | 2.20 | 2.52 | 10.09 |

PINN-identified parameters (10 seeds, full record): *E*<sub>i</sub> = 350 ± 7 kPa, *ε*<sub>p</sub> ≈ 7.3 %, *q*<sub>p</sub> ≈ 92.9 kPa. Measured: *q*<sub>p</sub> = 94.19 kPa at ε = 7.91 %, *c*<sub>u</sub> = 47.1 kPa.

## Repository layout

```
pinn-triaxial/
├── data/
│   └── README.md                 how to obtain Triaxialdata.csv (not included)
├── pinn_triaxial/
│   ├── data.py                   reading the record, seating / modelling rows
│   └── models.py                 PINN, data-only MLP, DC / MDC / polynomial baselines, metrics
├── scripts/
│   ├── 01_prepare_data.py        key test values  -> results/data_summary.json
│   ├── 02_run_experiments.py     E1-E5            -> results/experiments_raw.csv
│   ├── 03_run_curves.py          curves for plots -> results/curves.pkl
│   ├── 04_make_tables.py         summary tables   -> results/tables/
│   └── 05_make_figures.py        figure panels    -> results/figures/
├── results/                      saved outputs (tables, figures, raw results)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## How to reproduce

1. Install Python 3.10 or later, then the packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `Triaxialdata.csv` from Kaggle and put it in `data/` (see `data/README.md`).
3. Run the scripts in order from the repository folder:
   ```bash
   python scripts/01_prepare_data.py
   python scripts/02_run_experiments.py --workers 4
   python scripts/03_run_curves.py --workers 4
   python scripts/04_make_tables.py
   python scripts/05_make_figures.py
   ```
   Steps 2 and 3 train about 650 networks on the CPU: each experiment job takes about 10 s, so step 2 needs roughly 1 hour with one worker (about 15 minutes with `--workers 4`) and step 3 a few minutes. `--workers` sets the number of parallel processes. To check the set-up first, add `--quick` to steps 2–5: a few short runs whose outputs go to files ending in `_quick`, leaving the saved results untouched.

The runs are seeded. A re-run with PyTorch 2.16 matched the saved RMSE values to within 0.002 kPa; small differences in the last digits can appear with other versions or hardware. The saved results were produced with Python 3.13, PyTorch 2.15, NumPy 2.5, SciPy 1.18, pandas 2.3 and Matplotlib 3.11.

## Data

The test record is the *Triaxial test dataset* published on Kaggle by cleophaschebii (2023), https://www.kaggle.com/datasets/cleophaschebii/triaxial-dataset. It holds one test on a 38 mm × 76 mm specimen; the cell pressure σ<sub>3</sub> is not reported, so stresses are deviator stresses and *c*<sub>u</sub> is taken with φ<sub>u</sub> = 0. The file is not redistributed here; see `data/README.md`.

## Citation

If you use this code, please cite this repository (see `CITATION.cff`, or use **Cite this repository** on GitHub) and the dataset.

## License

Code: MIT License (see `LICENSE`). The dataset remains under the terms set by its owner on Kaggle.
