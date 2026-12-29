# Data

The scripts read `data/Triaxialdata.csv`. The file is not included in this repository.

**Source:** cleophaschebii (2023). *Triaxial test dataset* [Data set]. Kaggle.
https://www.kaggle.com/datasets/cleophaschebii/triaxial-dataset

**Steps**

1. Open the Kaggle page above, sign in and click **Download**.
2. Unzip the archive and copy `Triaxialdata.csv` into this `data/` folder.
3. Optional check: the file used in the study has 4412 bytes and SHA-256
   `ea92a60376dad3d37df8f4e24c8563387bfa34868cc4c099e3f984518f6506ed`
   (Windows: `certutil -hashfile Triaxialdata.csv SHA256`; Linux/macOS: `sha256sum Triaxialdata.csv`).

**Columns:** Time, Displacement (mm), Load (N), Failure Strain, Failure Area (mm²), Deviator Strain (actually deviator stress, N/cm²).

**Processing (scripts/01_prepare_data.py):**

- rows without load are dropped (84 records remain);
- the 5 seating rows with zero axial strain are excluded, leaving 79 modelling rows;
- deviator stress is converted from N/cm² to kPa (× 10);
- the area column equals A0/(1 − ε) with A0 = 1134.115 mm², hence D0 = 38 mm; displacement/strain gives L0 = 76 mm.

`data/processed/` is created by the scripts and is not tracked by git.
