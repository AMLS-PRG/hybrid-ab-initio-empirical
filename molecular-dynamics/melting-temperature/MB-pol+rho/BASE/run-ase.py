# NOTE: the published MB-pol+rho melting runs used a retrained MB-pol+rho model
# (MB-pol-260K-all-data-batch400-2, not distributed here). The MB-pol+rho model of
# this repository is used instead.
import numpy as np
from deepmd_jax.md import DPJaxCalculator
from ase import Atoms
from ase.md.npt import NPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase import units
from ase.io import read, write
from ase.md import MDLogger
from ase.calculators.plumed import Plumed

model_path="../../../../training-process/hybrid/MB-pol+rho/model.pkl"
atoms = read("coexistence_water-ice.lammps-data")
symbols = atoms.get_chemical_symbols()
type_map = {0: "O", 1: "H"}
symbol_to_type = {v: k for k, v in type_map.items()}
type_idx = np.array([symbol_to_type[s] for s in symbols])
print(type_idx)
print(atoms.get_masses())

calc_dp = DPJaxCalculator(model_path=model_path, type_idx=type_idx)

# Initialize velocities.
T_init = REPLACE  # Initial temperature in K - melting temperature
MaxwellBoltzmannDistribution(atoms, temperature_K=T_init)
timestep = 0.5 * units.fs

atoms.calc = calc_dp 

# Some parameters
ttime = 100 * units.fs
ptime = 1000 * units.fs
bulk_modulus = 10.0
pfactor = (ptime**2) * bulk_modulus * units.GPa

# Define dump coordinates function
def write_frame():
        dyn.atoms.write('md.xyz', append=True)

# Function to remove COM velocity
def remove_com():
    Stationary(atoms)

print("Starting MD")
# Set up the NPT ensemble.
dyn = NPT(atoms, timestep, temperature_K=T_init, externalstress=0.0, ttime=ttime, pfactor=pfactor, mask=np.array([[1,0,0],[0,1,0],[0,0,1]]))

dyn.attach(write_frame, interval=2000)
logger = MDLogger(dyn, atoms, 'md.log', stress=True, peratom=False, mode="a")
dyn.attach(logger, interval=200)
dyn.attach(remove_com, interval=20000)

n_steps = 10000000 # Number of steps to run
dyn.run(n_steps)
print("MD done!")

write("water-final.lammps-data",atoms)

