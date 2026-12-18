import h5py
import numpy as np

import tpysc as tp

# Pack the TPSC input parameters into dictionaries
parameters = {
    "mesh": {
        "T": 0.1,          # Temperature (in units of t)
        "nk1": 64,         # Number of k-points in one direction
        "wmax": 8,         # For IR basis, cutoff
        "IR_tol": 1e-12,   # For IR basis, tolerance
    },
    "dispersion": {
        "t": 1,            # First neighbour hopping
        "tp": 1,           # Second neighbour hopping
        "tpp": 0,          # Third neighbour hopping
    },
    "tpsc": {
        "U": 2.0,          # On-site Hubbard interaction strength (in units of t)
        "n": 1,            # Electron filling (density per site)
    },
}

mesh = tp.Mesh2D(**parameters["mesh"])
dispersion = tp.dispersions.calcDispersion2DSquare(mesh, **parameters["dispersion"])

tpsc = tp.Tpsc(mesh, dispersion)
tpsc.solve(**parameters["tpsc"])

# Save the parameters and main results as attributes, the self-energy as a dataset
with h5py.File("tpsc_run.hdf5", "w") as file:
    for name, values in parameters.items():
        file.create_group(name).attrs.update(values)
    file.create_group("results").attrs.update(tpsc.main_results)

    # The self-energy has axes (frequency, k2, k1)
    file["self_energy"] = tpsc.self_energy

# Rebuild the mesh from its saved parameters and load the self-energy
with h5py.File("tpsc_run.hdf5", "r") as file:
    loaded_mesh = tp.Mesh2D(**file["mesh"].attrs)
    self_energy = file["self_energy"][:]

# Evaluate the self-energy at n = 10, a frequency absent from the sparse grid
self_energy_n10 = loaded_mesh.get_specific_wn("f", self_energy, 10)

# Print its value at k = (pi, 0)
print(self_energy_n10.flat[loaded_mesh.get_ind_kpt(np.pi, 0)])
