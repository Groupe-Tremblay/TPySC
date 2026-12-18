import h5py
import numpy as np

import tpysc as tp
from tpysc.utils.symmetry import C4v

# Compute a dispersion with the symmetry of the square lattice
mesh = tp.Mesh2D(nk1=64, T=0.1, wmax=8)
dispersion = tp.dispersions.calcDispersion2DSquare(mesh, t=1, tp=1, tpp=0)

# Save the full array and its irreducible wedge
symmetry = C4v(mesh.nk1, mesh.nk2)
with h5py.File("dispersion.hdf5", "w") as file:
    file["full"] = dispersion
    file["wedge"] = symmetry.reduce(dispersion)

# Load both and rebuild the full array from the wedge
with h5py.File("dispersion.hdf5", "r") as file:
    full = file["full"][:]
    wedge = file["wedge"][:]
rebuilt = symmetry.expand(wedge)

# Compare the number of saved values and check the rebuilt array
print(f"Full array: {full.size} values, wedge: {wedge.size} values")
print("Arrays match:", np.allclose(full, rebuilt))
