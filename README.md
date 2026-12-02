# Hybrid ab initio and empirical machine learning models for the potential energy surface

**Authors:** Pablo Peña-Cano and Pablo M. Piaggi (CIC nanoGUNE)

This repository contains the scripts, trained models, input files, selected
simulation outputs and analysis notebooks needed to reproduce the results of:

> P. Peña-Cano and P. M. Piaggi, "Hybrid Ab Initio and Empirical Machine
> Learning Models for the Potential Energy Surface",
> *Phys. Rev. Lett.* **137**, 166102 (2026).
> [doi:10.1103/x3hc-52cp](https://doi.org/10.1103/x3hc-52cp)

The paper describes how to train a machine-learning potential (Deep Potential)
on two kinds of data at once:

- ab initio energies and forces (dataset A);
- experimental values of static observables, such as the density or the O–O
  radial distribution function (RDF) of liquid water.

During training, the ensemble average of each observable is computed on the
fly by reweighting a fixed molecular dynamics (MD) trajectory (dataset B).
Six models of water are trained and analysed:

| Model           | Ab initio data | Experimental target                              | Folder                                     |
|-----------------|----------------|--------------------------------------------------|--------------------------------------------|
| SCAN            | SCAN DFT       | none                                             | `training-process/SCAN`                    |
| SCAN+ρ          | SCAN DFT       | density at 300, 320 and 350 K (three points)     | `training-process/hybrid/SCAN+rho`         |
| SCAN+ρ (1 pt.)  | SCAN DFT       | density at T_MD = 324 K (Fig. 2)                 | `training-process/hybrid/SCAN+rho-singlepoint` |
| SCAN+RDF        | SCAN DFT       | experimental g_OO(r), 2.25–5 Å                   | `training-process/hybrid/SCAN+RDF`         |
| MB-pol          | MB-pol         | none                                             | `training-process/MB-pol`                  |
| MB-pol+ρ        | MB-pol         | density at T_MD = 257 K                          | `training-process/hybrid/MB-pol+rho`       |
| MB-pol+RDF      | MB-pol         | experimental g_OO(r), 2.25–5 Å                   | `training-process/hybrid/MB-pol+RDF`       |

Each of these folders holds the trained model (`model.pkl`), the training
script (`train.py`), an example Slurm script (`job.sh`) and, where available,
the training log (`progress.out.gz`).

## License and citation

Everything in this repository is released under the
[Creative Commons Attribution 4.0 International License (CC BY 4.0)](LICENSE).
You may use, modify and redistribute it for any purpose, as long as you
**cite the PRL article above**. Citation metadata is in
[CITATION.cff](CITATION.cff). Third-party data (the ab initio training sets
and the experimental references) stay under their original terms.

---

## Repository structure

```
.
├── data/
│   ├── ab-initio/            # dataset A: SCAN and MB-pol (download, see data/ab-initio/README.md)
│   └── experiment/           # experimental references
│       ├── density/          #   NIST and Hare & Sorensen density of liquid water
│       ├── diffusion/        #   self-diffusion coefficient (Easteal et al.)
│       └── rdf/              #   X-ray g_OO(r) (Skinner et al.) -> target.npy used for training
├── training-process/         # training scripts, trained models and training logs
│   ├── SCAN/  MB-pol/        #   purely ab initio models (step 1)
│   └── hybrid/               #   hybrid models (step 3)
├── molecular-dynamics/
│   ├── liquid-water.data         # 64 H2O, initial configuration for dataset-B runs
│   ├── liquid-water-288.data     # 288 H2O, initial configuration for property runs
│   ├── coexistence_water-ice.data# ice Ih / liquid slab for the melting temperature
│   ├── ab-initio/            # MD with the SCAN and MB-pol models
│   │   ├── SCAN/{300K,320K,350K}/dataset   # dataset B for SCAN+ρ (and 320K for SCAN+ρ 1 pt.)
│   │   ├── SCAN/338K/dataset               # dataset B for SCAN+RDF
│   │   ├── SCAN/342K/                      # RDF of SCAN at T_MD+18 K (Fig. 4)
│   │   ├── MB-pol/260K/dataset             # dataset B for MB-pol+ρ
│   │   ├── MB-pol/278K/dataset             # dataset B for MB-pol+RDF
│   │   ├── MB-pol/275K/                    # RDF of MB-pol at T_MD+18 K (Fig. 4)
│   │   └── */density*isobar, */diffusion   # templates for the density isobars and diffusion
│   ├── hybrid/               # same property runs with the hybrid models
│   ├── melting-temperature/  # direct-coexistence runs (all six models)
│   ├── ice-density/          # NPT runs of ice Ih at T_m (density of ice Ih)
│   └── ice-polymorphs/       # energy vs density curves of ices Ih, II, III, V, VI, VII
└── notebook/                 # analysis and figure notebooks
```

---

## Installation

You need a machine with an NVIDIA GPU and **CUDA 12** to train models and run
MD in reasonable times. The analysis notebooks run on a CPU.

```bash
# 1. Clone this repository
git clone https://github.com/AMLS-PRG/hybrid-ab-initio-empirical
cd hybrid-ab-initio-empirical

# 2. Create a virtual environment (Python 3.11 was used)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 3. Install DeePMD-JAX (version with support for observables)
git clone https://github.com/AMLS-PRG/deepmd-jax
pip install -e deepmd-jax

# 4. Install the remaining packages
pip install -r requirements.txt
```

The repository doesn't use Git LFS. No file is larger than 50 MB.

Package versions used in this work: Python 3.11.13, JAX 0.9.0.1, Flax 0.12.4,
Optax 0.2.6, JAX MD 0.2.27, ASE 3.27.0, Matplotlib 3.10.8, pandas 3.0.1,
IPyKernel 7.2.0, gpustat 1.1.1.

### Ab initio data

Steps 1 and 3 need the ab initio datasets, which aren't included here.
[data/ab-initio/README.md](data/ab-initio/README.md) explains where to
download them and where to put them:

- SCAN: <https://www.aissquare.com/datasets/detail?pageType=datasets&id=1>
- MB-pol: <https://github.com/sigbjobo/Quantum-phase-diagram-of-water/tree/main/Model/TrainingSet/training>

---

## Workflow to train a hybrid model

All scripts use paths relative to the repository root. Run each one from the
folder that contains it. The `job.sh` files are the Slurm scripts used on our
clusters (DIPC Hyperion and MareNostrum 5). Adapt the account, partition and
environment lines to your system, or run `python train.py` /
`python simulate.py` directly.

### Step 1: train a model on ab initio data only

```bash
cd training-process/SCAN        # or training-process/MB-pol
python train.py                 # writes model.pkl and progress.out
```

These are standard energy and force models (`model_type='energy'`), trained
for 10^6 steps with a 6 Å cutoff. The trained models are already included as
`model.pkl`, so you can skip this step.

### Step 2: run MD with the ab initio model and build dataset B

Run an NPT simulation (1 bar) of 64 water molecules with the step-1 model, at
the temperature where the observable will be fitted:

```bash
cd molecular-dynamics/ab-initio/SCAN/320K
python simulate.py              # 10 ns NPT run with DeePMD-JAX / JAX MD, writes the trajectory
```

Then extract dataset B: the box, coordinates, model energy E(R; θ0) and
instantaneous observable of each frame. Use the notebook
`dataset/extract_data.ipynb` and the script `dataset/raw_to_set.sh`, which
converts the `.raw` files into DeePMD `set.*` folders of 2000 frames. The
observable is the density (in g/cm³) for the ρ models. For the RDF models it
is the instantaneous g_OO(r) on the same grid as
`data/experiment/rdf/target.npy` (276 bins between 2.25 and 5 Å).

**The datasets B used in the paper are included** (10,000 frames each) in
`molecular-dynamics/ab-initio/{SCAN,MB-pol}/<T>K/dataset/`, so step 3 can be
run without repeating step 2.

| Dataset B                                | Used by                     | Observable    |
|------------------------------------------|-----------------------------|---------------|
| `ab-initio/SCAN/300K/dataset`, `320K`, `350K` | SCAN+ρ                 | density       |
| `ab-initio/SCAN/320K/dataset`            | SCAN+ρ (1 pt.)              | density       |
| `ab-initio/SCAN/338K/dataset`            | SCAN+RDF                    | g_OO(r)       |
| `ab-initio/MB-pol/260K/dataset`          | MB-pol+ρ                    | density       |
| `ab-initio/MB-pol/278K/dataset`          | MB-pol+RDF                  | g_OO(r)       |

### Step 3: train the hybrid model

```bash
cd training-process/hybrid/SCAN+rho
python train.py
```

Each training iteration has two parts. First, a standard energy and force
step on dataset A. Second, an observable step on a mini-batch of dataset B,
where ⟨O⟩(θ) is reweighted on the fly and its squared error with respect to
experiment is minimised. The main options of `train()` with
`model_type='observables'` are:

| Parameter               | Meaning |
|-------------------------|---------|
| `train_data_path`       | List of ab initio (dataset A) folders. |
| `train_data_path_obs`   | Dataset B folder(s). To fit several temperatures, give a list of lists: one inner list of folders per temperature. |
| `temperature`           | Temperature (K) used in the reweighting weights. Use a list for several temperatures. |
| `target_observable`     | Experimental value: a float (e.g. density in g/cm³), the path to a `.npy` array (e.g. the RDF target), or a list with one value per temperature. Use the same units as the observable in dataset B. |
| `batch_size_observable` | Mini-batch size used to compute the ensemble average (100–1000 here). |
| `obs_step_every`        | Do the observable step once every N iterations. |
| `s_pref_obs`, `l_pref_obs` | Start and limit prefactors p_O of the observable term in the loss. |

The training log `progress.out` includes, for each iteration, the energy,
force and observable losses, the non-reweighted and reweighted averages of the
observable, and the effective sample size (ESS) of the reweighting.

### Step 4: test the hybrid model with MD

Run MD with the new model and compute the properties, for example
`molecular-dynamics/hybrid/SCAN+rho/342K/simulate.py` followed by `rdf.py`.
All property runs use 288 water molecules (`liquid-water-288.data`).

Density isobars and diffusion coefficients are computed with many independent
simulations. In folders such as `molecular-dynamics/*/*/density_isobar` and
`.../diffusion`:

```bash
bash run.sh
```

`run.sh` creates one `<T>K/<seed>/` folder for each temperature and seed,
fills in `TEMPERATURE`, `SEED` and `REPO_ROOT` in the `simulate.py` template,
and submits the jobs with `sbatch`. At most `MAX_CONCURRENT` jobs are queued
at a time. Edit the temperature range and the number of seeds at the top of
`run.sh`.

---

## Other properties (Table I and Supplemental Material)

These calculations use the ASE interface of DeePMD-JAX (`DPJaxCalculator`):

- **Melting temperature** (`molecular-dynamics/melting-temperature/<model>/`).
  These are direct-coexistence simulations of an ice Ih / liquid slab
  (`coexistence_water-ice.data`) in the NPT ensemble at several temperatures.
  The temperature at which the potential energy neither grows (melting) nor
  drops (freezing) gives T_m.
  - SCAN family: `simulate.py` (DeePMD-JAX), set up for each temperature with
    `submit.sh`. Outputs are in `<T>K/deepmd_jax.stdout.gz`.
  - MB-pol family: `run-ase.py` (ASE NPT), set up for each temperature from
    `BASE/` with `run.sh`. Outputs are in `<T>K/md.log.gz`.
- **Density of ice Ih at T_m** (`molecular-dynamics/ice-density/<model>/`).
  `run-ase.py` runs NPT on ice Ih (`Ih.lammps-data`, 288 molecules) at the
  melting temperature of each model. `analyze.py` prints the average density.
  The trajectories (165 MB each) are replaced by the per-frame volume and
  density in `density.dat`, which `analyze.py` reads. Running
  `python analyze.py` in each folder gives ρ_Ih of Table I.
- **Lattice energies of ice polymorphs**
  (`molecular-dynamics/ice-polymorphs/<model>/<ice>/`). `script.py` relaxes
  each polymorph (cell and positions), then scans the density with fixed-cell
  relaxations, and writes `energy_density.dat`. Relaxed structures
  (`*-relaxed.lammps-data`) and optimiser logs are included. The intermediate
  `ice_rho_*.lammps-data` structures are regenerated by the script.

---

## Notebooks and reproduction of figures

Open the notebooks from inside the `notebook/` folder.

| Notebook                                 | Paper content | Data needed | Included? |
|------------------------------------------|---------------|-------------|-----------|
| `RDF.ipynb`                              | Fig. 4, RDF peak position and height (Table I) | `molecular-dynamics/*/*/<T>K/rdf/*.npy` | yes |
| `melting-and-ice-polymorphs.ipynb`       | Fig. 5, melting curves and T_m (Table I), E(ρ) curves of ice polymorphs (SM) | `melting-temperature/`, `ice-polymorphs/` | yes |
| `training-for-SI.ipynb`                  | Training curves of all models (SM) | `training-process/**/progress.out.gz` | partially (see below) |
| `Training.ipynb`                         | Fig. 2 | `training-process/hybrid/SCAN+rho-singlepoint/progress.out.gz` | no |
| `Density.ipynb`                          | Fig. 3, ρ_max and T_MD (Table I) | `*/density_isobar/<T>K/<seed>/deepmd_jax.stdout` | no |
| `MSD.ipynb`, `Diffusion-coefficient.py`, `Diffusion-coefficient.ipynb` | D (Table I), diffusion analysis (SM) | `*/diffusion/<T>K/<seed>/md.xyz`; the `.py` script writes CSV files to `notebook/tmp/` and the notebook reads them | no |
| `Parity-plots.ipynb`                     | Parity plots and error distributions, RMSE E and f (Table I, SM) | `training-process/**/{dft,predictions}_{energies,forces}.npy`, produced by `training-process/SCAN/predictions.py` (needs dataset A) | no |
| `data/experiment/rdf/get_rdf.ipynb`      | Builds the RDF target `target.npy` from the X-ray data | `data/experiment/rdf/` | yes |

Where the data is missing, you can produce it with the scripts in this
repository (steps 2–4), or download the full outputs from the Zenodo record
of the paper (ref. [32] of the article).

## Data not included in this repository

To keep the repository small and free of Git LFS, these files are left out:

- the ab initio training sets (dataset A), which are third-party data (see
  above);
- MD trajectories (`*.xyz`), including the trajectories behind dataset B and
  the diffusion runs. Reduced quantities derived from them (`rdf/*.npy`,
  `density.dat`, dataset B `set.*` files) are included where they were
  available;
- the raw outputs of the density-isobar and diffusion simulations, the
  parity-plot predictions, and the training logs of SCAN+ρ, SCAN+ρ (1 pt.) and
  MB-pol+ρ (more than 100 MB each).

Large text outputs that are included are gzip-compressed (`*.gz`).
`numpy.genfromtxt` and `pandas.read_csv` read them directly.

## Notes and known caveats

- **SCAN model for ice properties.** The published SCAN results for ice Ih
  density and ice polymorphs were obtained with a SCAN model trained for 10^7
  steps, which isn't distributed here. The scripts point to the 10^6-step SCAN
  model of `training-process/SCAN`, so small differences are expected.
- **MB-pol+ρ melting runs.** The published runs used a retrained MB-pol+ρ model
  (`MB-pol-260K-all-data-batch400-2`), which isn't distributed here. The
  scripts point to `training-process/hybrid/MB-pol+rho/model.pkl`.
- **SCAN+RDF reweighting.** SCAN+RDF reweights dataset B generated at 338 K
  with `temperature=342` (T_MD + 18 K). This is how the model in the paper was
  trained.
- Dataset B was generated with 64 molecules (`liquid-water.data`). All the
  reported properties were computed with 288 molecules
  (`liquid-water-288.data`).

## Contact

If you have trouble reproducing the results, please open an issue or contact
Pablo M. Piaggi (CIC nanoGUNE).
