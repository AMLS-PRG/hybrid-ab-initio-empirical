from deepmd_jax.md import TrajDumpSimulation, TrajDump
import ase.io
from ase import Atoms
import numpy as np
import os

atoms = ase.io.read('REPO_ROOT/molecular-dynamics/liquid-water-288.data', format="lammps-data")

lammps_type = atoms.get_array('type')      # 1-based LAMMPS atom types
type_idx = np.array(lammps_type) - 1       # 0-based: 0->O, 1->H
box = np.array(atoms.get_cell())           # (3,3) Angstroms
initial_position = atoms.get_positions()   # Angstroms

# Build an Atoms object with the CORRECT element labels for the XYZ dump.
# mass=[16, 2] means type 0 = O, type 1 = H.
symbols = np.array(['O', 'H'])[type_idx]
dump_atoms = Atoms(symbols=list(symbols),
                   positions=initial_position,
                   cell=box, pbc=True)

sim = TrajDumpSimulation(
    model_path='REPO_ROOT/training-process/hybrid/MB-pol+RDF/model.pkl',
    box=box,                           # Angstroms
    type_idx=type_idx,                 # index-element map must match the training dataset
    mass=[16, 2],                      # Oxygen, Hydrogen
    routine='NPT',                     # Nosé-Hoover
    dt=0.5,                            # femtoseconds
    initial_position=initial_position, # Angstroms
    temperature=TEMPERATURE,                   # Kelvin
    seed=SEED,
    report_interval=100,               # log every 100 steps
    pressure=1.0,                      # bar
)

n_steps = 10000000  # 5 ns at dt=0.5 fs

# Dump atomic positions every 2000 steps in extended-XYZ format.
traj_file = "md.xyz"
if os.path.exists(traj_file):
    os.remove(traj_file)

sim.run(
    n_steps,
    [
        TrajDump(dump_atoms, traj_file, 1000, append=True),
    ],
)