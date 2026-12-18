import matplotlib.pyplot as plt
import numpy as np

import tpysc as tp
from tpysc.utils.ac import pade
from tpysc.utils.symmetry import C4v

# Pack the TPSC input parameters into dictionaries (hole-doped square lattice)
parameters = {
    "mesh": {
        "T": 0.1,          # Temperature (in units of t)
        "nk1": 64,         # Number of k-points in one direction
        "wmax": 8,         # For IR basis, cutoff
        "IR_tol": 1e-12,   # For IR basis, tolerance
    },
    "dispersion": {
        "t": 1,            # First neighbour hopping
        "tp": -0.3,        # Second neighbour hopping
        "tpp": 0,          # Third neighbour hopping
    },
    "tpsc": {
        "U": 2.0,          # On-site Hubbard interaction strength (in units of t)
        "n": 0.85,         # Electron filling (density per site)
    },
}

# Run TPSC
mesh = tp.Mesh2D(**parameters["mesh"])
dispersion = tp.dispersions.calcDispersion2DSquare(mesh, **parameters["dispersion"])
tpsc = tp.Tpsc(mesh, dispersion)
tpsc.solve(**parameters["tpsc"])

# Settings of the analytic continuation
N_MATSUBARA = 100          # Number of Matsubara frequencies given to the Padé
ETA = 0.005                # Broadening of the real frequency, omega + i*eta
OMEGA = np.array([0.0])    # Real frequencies, the Fermi surface is at omega = 0

# Evaluate the self-energy on the first N_MATSUBARA Matsubara frequencies
omega_n = (2 * np.arange(N_MATSUBARA) + 1) * np.pi * mesh.T
sigma_iwn = mesh.get_specific_wn("F", tpsc.self_energy, np.arange(N_MATSUBARA))

# Continue the irreducible wedge of the Brillouin zone, then expand to the full grid
symmetry = C4v(mesh.nk1, mesh.nk2)
sigma_wedge_iwn = symmetry.reduce(sigma_iwn)
print(f"Padé on {len(symmetry.wedge_ix)} k-points instead of {mesh.nk}")

sigma_wedge = np.stack([pade(omega_n, sigma_k, OMEGA, ETA)
                        for sigma_k in sigma_wedge_iwn.T], axis=1)
sigma = symmetry.expand(sigma_wedge)

# Rebuild the Green's function and compute the spectral function.
green = 1 / (OMEGA[:, None, None] + 1j * ETA - dispersion + tpsc.mu2 - sigma)
spectral_function = -2 * green.imag[0]

# Plot the spectral function, the Fermi surface is the bright line
fig, ax = plt.subplots()
image = ax.imshow(spectral_function, origin="lower", extent=(0, 2*np.pi, 0, 2*np.pi))
ax.set_xlabel(r"$k_x$")
ax.set_ylabel(r"$k_y$")
fig.colorbar(image, label=r"$A(k, 0) = -2 \mathrm{Im} G(k, 0)$")
plt.show()
