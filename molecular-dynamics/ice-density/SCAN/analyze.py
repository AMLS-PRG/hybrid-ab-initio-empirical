"""Average density of ice Ih at the melting temperature of each model.

If the trajectory ``md.xyz`` (written by ``run-ase.py``) is present, the
density of every frame is computed from the cell volume and stored in
``density.dat``. The trajectories are not distributed in the GitHub
repository because of their size (~165 MB each), so by default the script
reads the pre-computed time series in ``density.dat``.
"""
import os

import numpy as np
from ase.units import mol

n_molecules = 288        # 288 H2O molecules
M_H2O = 18.01528         # g/mol
mass = n_molecules * M_H2O / mol   # total mass in g (ASE mol = Avogadro number)

if os.path.exists("md.xyz"):
    from ase.io import iread

    volumes = np.array([atoms.get_volume() for atoms in iread("md.xyz", ":")])  # Å^3
    densities = mass / (volumes * 1e-24)                                         # g/cm^3
    np.savetxt(
        "density.dat",
        np.column_stack([np.arange(len(volumes)), volumes, densities]),
        header="frame volume(A^3) density(g/cm^3)  [one frame every 2000 MD steps = 1 ps]",
        fmt=["%d", "%.6f", "%.6f"],
    )
else:
    densities = np.loadtxt("density.dat")[:, 2]

print(f"Average density: {np.mean(densities):.3f} g/cm^3")
