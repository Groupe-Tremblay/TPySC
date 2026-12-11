import numpy as np
import pytest
from pathlib import Path

from tpysc.utils.ac import pade


@pytest.mark.parametrize("n_matsubara", [6, 10, 20, 40])
def test_pade_recovers_two_pole_function(n_matsubara: int) -> None:
    """
    Matsubara data from an exactly rational function, ``G(z) = sum_i w_i / (z - e_i)``,
    must be continued to ``G(omega + i*eta)`` up to rounding errors, whatever the number
    of Matsubara points used.
    """
    beta = 10.
    eta = 1e-3
    poles = np.array([-1., 0.5])
    weights = np.array([0.4, 0.6])

    def green(z: np.ndarray) -> np.ndarray:
        return np.sum(weights / (z[:, np.newaxis] - poles), axis=1)

    omega_n = (2 * np.arange(n_matsubara) + 1) * np.pi / beta
    omega = np.linspace(-3., 3., 41)

    result = pade(omega_n, green(1.j * omega_n), omega, eta)

    np.testing.assert_allclose(result, green(omega + 1.j * eta), rtol=0., atol=1e-10)


# (data file, reference file, wmin, wmax, number of real frequencies, absolute tolerance).
# The reference files come from the original implementation (Acheche, 2017) whose settings
# are not documented, hence the loose tolerances.
REFERENCE_CASES = {
    "cubic_lattice": ("green_function_cubic.dat", "expected_result_cubic_lattice.dat",
                      -4.5, 4.5, 301, 6e-2),
    "self_energy": ("Self_U6beta_80.txt", "expected_result_Self_energy.dat",
                    -2., 2., 301, 2e-3),
}


@pytest.mark.parametrize("case", REFERENCE_CASES)
def test_pade_matches_reference(pade_data_dir: Path, case: str) -> None:
    """
    The continuation of the reference Matsubara data agrees with the output of the original
    implementation within the tolerance of the case.
    """
    data_file, reference_file, wmin, wmax, nbr_w, atol = REFERENCE_CASES[case]
    data = np.genfromtxt(pade_data_dir / data_file)
    reference = np.genfromtxt(pade_data_dir / reference_file)
    omega = np.linspace(wmin, wmax, nbr_w)

    result = pade(data[:, 0], data[:, 1] + 1.j * data[:, 2], omega)

    np.testing.assert_allclose(omega, reference[:, 0], rtol=0., atol=1e-8)
    np.testing.assert_allclose(result.real, reference[:, 1], rtol=0., atol=atol)
    np.testing.assert_allclose(result.imag, reference[:, 2], rtol=0., atol=atol)


def test_pade_self_energy_is_fermi_liquid(pade_data_dir: Path) -> None:
    """
    The half-filled DMFT/IPT self-energy at ``U = 6t`` is a Fermi liquid: ``Re Sigma(0) = U/2``
    and ``Im Sigma(omega) - Im Sigma(0)`` grows as ``omega**2`` near the Fermi level.
    """
    data = np.genfromtxt(pade_data_dir / REFERENCE_CASES["self_energy"][0])
    omega = np.array([0., 0.05, 0.1])

    sigma = pade(data[:, 0], data[:, 1] + 1.j * data[:, 2], omega)

    assert sigma[0].real == pytest.approx(3., abs=1e-6)
    growth = sigma.imag - sigma[0].imag
    assert growth[2] / growth[1] == pytest.approx(4., rel=0.1)
