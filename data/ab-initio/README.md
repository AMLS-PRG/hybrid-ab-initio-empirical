# Ab initio training sets (dataset A)

The ab initio energies and forces used to train the models aren't
redistributed here. They were produced by other groups, and the two sets
together take several GB. Download them from their original sources and put
them in this folder, so that you end up with:

```
data/ab-initio/
├── SCAN/
│   ├── data_050820/
│   ├── data_051920/
│   ├── data_high_pressure/
│   ├── data_high_pressure2/
│   ├── data.init/
│   └── data.iters/
└── MB-pol/
    ├── 00_dlpoly_198K/ ... 00_dlpoly_368K/
    ├── 01_MB-polRefLiquidHighPressure_198K/ ... _298K/
    ├── 05_DPUnstable_198K/ ... _500K/
    └── 06_DPLessAcc_288K/ ... _338K/
```

Git ignores both folders (see `.gitignore`), so they won't be committed by
accident.

## SCAN

The SCAN dataset is the one from L. Zhang, H. Wang, R. Car and W. E,
*Phys. Rev. Lett.* **126**, 236001 (2021), which covers liquid water and many
ice polymorphs over a wide range of temperatures and pressures.

- Download: <https://www.aissquare.com/datasets/detail?pageType=datasets&id=1>

After you unpack it, the subfolders listed above must be directly under
`data/ab-initio/SCAN/`. Each system is in DeePMD format (`type.raw` plus
`set.*/{box,coord,energy,force}.npy`). The exact list of systems used is in
`training-process/SCAN/train.py`.

## MB-pol

The MB-pol dataset is the one from S. L. Bore and F. Paesani,
*Nat. Commun.* **14**, 3349 (2023).

- Download: <https://github.com/sigbjobo/Quantum-phase-diagram-of-water/tree/main/Model/TrainingSet/training>

Copy the system folders (`00_dlpoly_*`, `01_MB-polRefLiquidHighPressure_*`,
`05_DPUnstable_*`, `06_DPLessAcc_*`) directly into `data/ab-initio/MB-pol/`.
The exact list of systems used is in `training-process/MB-pol/train.py` and
`training-process/hybrid/MB-pol+*/train.py`.

If your copy of either dataset uses different folder names, edit the
`train_data_path` lists in the corresponding `train.py` scripts.
