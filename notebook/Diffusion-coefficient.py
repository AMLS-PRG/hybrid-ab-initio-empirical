import numpy as np
from ase import Atoms
import ase.io as aseio
import pandas as pd
import os.path

def diff_coef(trajectory, dt_fs, max_displacement=7, unwrap_positions=True):
    """
    Calculate diffusion coefficient for Oxygen atoms using unwrapped positions.
    
    This function unwraps atomic positions to account for PBC, then calculates
    the Mean Squared Displacement (MSD) and diffusion coefficient using the
    Einstein relation: D = slope(MSD vs time) / 6
    
    Parameters
    ----------
    trajectory : list of Atoms
        ASE Atoms objects from a trajectory file
    dt_fs : float
        Timestep in femtoseconds
    max_displacement : float
        Maximum allowed displacement between frames (Å). Larger jumps are 
        assumed to be PBC wrapping and are corrected. Default: 10 Å
    n_parts : int
        Number of segments to divide trajectory for error estimation. Default: 4
    
    Returns
    -------
    dict with keys:
        'times_ps' : np.ndarray
            Time axis in picoseconds
        'msd' : np.ndarray
            Mean Squared Displacement (Å²)
        'diff_coeff_cms' : float
            Diffusion coefficient in cm²/s
        'error_cms' : float
            Error in diffusion coefficient in cm²/s
        'slope' : float
            Slope of MSD vs time fit (Å²/ps)
        'intercept' : float
            Intercept of MSD vs time fit
        'pos_unwrapped' : np.ndarray
            Unwrapped positions, shape (n_frames, n_atoms, 3)
        'O_indices' : list
            Indices of Oxygen atoms
    """
    
    if unwrap_positions:
        # ===== UNWRAP POSITIONS =====
        # Extract Oxygen indices and wrapped positions
        O_indices = [atom.index for atom in trajectory[0] if atom.symbol == "O"]
        pos_wrapped = np.array([atoms.get_positions()[O_indices] for atoms in trajectory])
        cells = np.array([atoms.get_cell() for atoms in trajectory])
        
        n_frames = len(trajectory)
        n_atoms = len(O_indices)
        
        print(f"Processing {n_frames} frames for {n_atoms} Oxygen atoms...")
        
        # Initialize unwrapped positions with the first frame
        pos_unwrapped = np.zeros((n_frames, n_atoms, 3))
        pos_unwrapped[0] = pos_wrapped[0].copy()
        
        # For each frame, correct positions based on PBC wrapping
        for frame in range(1, n_frames):
            displacement = pos_wrapped[frame] - pos_wrapped[frame - 1]
            cell = cells[frame]
            cell_diag = np.diag(cell)
            
            # If the atom crossed the boundary once, correct the sign:
            # very positive jump -> subtract cell length
            # very negative jump -> add cell length
            for atom in range(n_atoms):
                for dim in range(3):
                    if displacement[atom, dim] > max_displacement:
                        displacement[atom, dim] -= cell_diag[dim]
                    elif displacement[atom, dim] < -max_displacement:
                        displacement[atom, dim] += cell_diag[dim]
            
            pos_unwrapped[frame] = pos_unwrapped[frame - 1] + displacement
    else:
        # If positions are already unwrapped, just extract them
        O_indices = [atom.index for atom in trajectory[0] if atom.symbol == "O"]
        pos_unwrapped = np.array([atoms.get_positions()[O_indices] for atoms in trajectory])
        n_frames = len(trajectory)
        print(f"Using provided unwrapped positions for {n_frames} frames and {len(O_indices)} Oxygen atoms.")
    # ===== CALCULATE DIFFUSION COEFFICIENT =====
    # Calculate displacement relative to first frame
    displacements = pos_unwrapped - pos_unwrapped[0]
    
    # Compute MSD
    sq_dist = np.sum(displacements**2, axis=-1)
    msd = np.mean(sq_dist, axis=-1)
    
    # Time axis in Picoseconds
    times_ps = np.arange(n_frames) * (dt_fs / 1000.0)
    
    # Linear fit (Einstein Relation)
    slope, intercept = np.polyfit(times_ps, msd, 1)
        
    # D = slope / 6 in A^2 / ps
    diff_coeff_aps = slope / 6.0
    
    # Convert to cm^2 / s (1 A^2/ps = 1e-4 cm^2/s)
    diff_coeff_cms = diff_coeff_aps * 1e-4
    
    return {
        'times_ps': times_ps,
        'msd': msd,
        'diff_coeff_cms': diff_coeff_cms,
        'slope': slope,
        'intercept': intercept,
        'pos_unwrapped': pos_unwrapped,
        'O_indices': O_indices
    }

path_md = f'../molecular-dynamics/ab-initio/SCAN/diffusion/'
path_tmp = 'tmp/mb-pol/diffusion_density.csv'
temps = []
diffusions = []
stds = []
for temp in range(245,366,5):
    temp_diffs = []
    for i in range(1,11):
        path = path_md + f'{temp}K/{i}/md.xyz'
        atoms = aseio.read(path, index=':')
        _diff_coef = diff_coef(atoms, 500, unwrap_positions=False)
        temp_diffs.append(_diff_coef['diff_coeff_cms'])
    temps.append(temp)
    diffusions.append(np.mean(temp_diffs))
    stds.append(np.std(temp_diffs))
temps = np.array(temps)
diffusions = np.array(diffusions)
stds = np.array(stds)

df_rdf = pd.DataFrame({'Temperature': temps, 'Diffusion': diffusions, 'STD': stds})
df_rdf.to_csv(path_tmp)