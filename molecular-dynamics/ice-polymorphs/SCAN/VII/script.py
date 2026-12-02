# NOTE: the published SCAN ice results were obtained with a SCAN model trained for 10^7 steps
# (not distributed here). The 10^6-step SCAN model of this repository is used instead.
import numpy as np

from ase.io import read, write
from ase.optimize import BFGS
from ase.filters import ExpCellFilter

from deepmd_jax.md import DPJaxCalculator


# ----------------------------------------------------------------------
# User settings
# ----------------------------------------------------------------------

model_path = (
    "../../../../training-process/SCAN/model.pkl"
)

input_file = "iceVII.lammps-data"

# Convergence criteria
fmax_cell = 0.01   # eV/Å
fmax_atoms = 0.01  # eV/Å

# Density scan parameters
n_points = 30
density_scale_range = np.linspace(0.85, 1.15, n_points)

# Relax atomic coordinates at each fixed density?
relax_atoms_at_each_density = True

# Conversion constant:
# rho [g/cm^3] = mass [amu] * AMU_TO_G / volume [Å^3]
AMU_TO_G = 1.66053906660


# ----------------------------------------------------------------------
# Read structure and initialize calculator
# ----------------------------------------------------------------------

atoms = read(input_file, Z_of_type={1:1,2:8})

symbols = atoms.get_chemical_symbols()

type_map = {0: "O", 1: "H"}
symbol_to_type = {v: k for k, v in type_map.items()}

type_idx = np.array([symbol_to_type[s] for s in symbols])

calc_dp = DPJaxCalculator(
    model_path=model_path,
    type_idx=type_idx,
)

atoms.calc = calc_dp

# Total mass of the simulation cell (constant throughout)
total_mass_amu = atoms.get_masses().sum()


# ----------------------------------------------------------------------
# Full relaxation: atomic coordinates + cell
# ----------------------------------------------------------------------

print("Starting variable-cell optimization...")

ecf = ExpCellFilter(atoms)

opt = BFGS(ecf, logfile="relax.log")
opt.run(fmax=fmax_cell)

print("Optimization complete.")

write("iceVII-relaxed.lammps-data", atoms)

e0 = atoms.get_potential_energy()
v0 = atoms.get_volume()

rho0 = total_mass_amu * AMU_TO_G / v0

print("\nRelaxed structure:")
print(f"  Energy  = {e0:.6f} eV")
print(f"  Volume  = {v0:.6f} Å³")
print(f"  Density = {rho0:.6f} g/cm³")


# ----------------------------------------------------------------------
# Generate E(rho) curve
# ----------------------------------------------------------------------

ref_cell = atoms.get_cell().copy()

results = []

print("\nGenerating energy-density curve...\n")

for rho_scale in density_scale_range:

    target_density = rho0 * rho_scale

    # Compute target volume corresponding to target density
    target_volume = total_mass_amu * AMU_TO_G / target_density

    # Isotropic scaling factor for cell vectors
    volume_scale = target_volume / v0
    length_scale = volume_scale ** (1.0 / 3.0)

    test_atoms = atoms.copy()
    test_atoms.calc = calc_dp

    new_cell = ref_cell * length_scale
    test_atoms.set_cell(new_cell, scale_atoms=True)

    # Relax atomic positions at fixed cell
    if relax_atoms_at_each_density:

        opt = BFGS(
            test_atoms,
            logfile=f"opt_rho_{target_density:.3f}.log"
        )

        opt.run(fmax=fmax_atoms)

    energy = test_atoms.get_potential_energy()
    volume = test_atoms.get_volume()

    density = total_mass_amu * AMU_TO_G / volume

    results.append([density, energy])

    print(
        f"Target density = {target_density:.4f} g/cm³ | "
        f"Actual density = {density:.4f} g/cm³ | "
        f"Energy = {energy:.6f} eV"
    )

    write(
        f"ice_rho_{density:.3f}.lammps-data",
        test_atoms
    )


# ----------------------------------------------------------------------
# Save results
# ----------------------------------------------------------------------

results = np.array(results)

# Sort by increasing density
results = results[np.argsort(results[:, 0])]

np.savetxt(
    "energy_density.dat",
    results,
    header="Density(g/cm^3) Energy(eV)"
)

print("\nDone.")
print("Results written to energy_density.dat")
