from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tpysc.utils.ac import pade

# Matsubara data and the expected results of the original implementation
repository = Path(__file__).parent.parent
data_dir = repository / "tests" / "data" / "pade"

# Self-energy: columns are omega_n, Re Sigma(i omega_n), Im Sigma(i omega_n)
data_sigma = np.genfromtxt(data_dir / "Self_U6beta_80.txt")
omega_n_sigma = data_sigma[:, 0]
sigma_iwn = data_sigma[:, 1] + 1j * data_sigma[:, 2]

# Continue to real frequency, then read the expected result (omega, Re, Im)
omega_sigma = np.linspace(-2, 2, 301)
sigma = pade(omega_n_sigma, sigma_iwn, omega_sigma)
expected_sigma = np.genfromtxt(data_dir / "expected_result_Self_energy.dat")

# Green's function of a cubic lattice, same file format
data_green = np.genfromtxt(data_dir / "green_function_cubic.dat")
omega_n_green = data_green[:, 0]
green_iwn = data_green[:, 1] + 1j * data_green[:, 2]

omega_green = np.linspace(-4.5, 4.5, 301)
green = pade(omega_n_green, green_iwn, omega_green)
expected_green = np.genfromtxt(data_dir / "expected_result_cubic_lattice.dat")

# The lines are the expected results and the dots are the Padé
fig, (ax_sigma, ax_green) = plt.subplots(1, 2, figsize=(10, 4))

ax_sigma.plot(expected_sigma[:, 0], expected_sigma[:, 1], "k-", label="Expected, Re")
ax_sigma.plot(expected_sigma[:, 0], expected_sigma[:, 2], "k--", label="Expected, Im")
ax_sigma.plot(omega_sigma, sigma.real, "C0.", label="Padé, Re")
ax_sigma.plot(omega_sigma, sigma.imag, "C1.", label="Padé, Im")
ax_sigma.set_title("Self-energy")
ax_sigma.set_xlabel(r"$\omega$")
ax_sigma.legend()

ax_green.plot(expected_green[:, 0], expected_green[:, 1], "k-", label="Expected, Re")
ax_green.plot(expected_green[:, 0], expected_green[:, 2], "k--", label="Expected, Im")
ax_green.plot(omega_green, green.real, "C0.", label="Padé, Re")
ax_green.plot(omega_green, green.imag, "C1.", label="Padé, Im")
ax_green.set_title("Green's function")
ax_green.set_xlabel(r"$\omega$")
ax_green.legend()

plt.show()
