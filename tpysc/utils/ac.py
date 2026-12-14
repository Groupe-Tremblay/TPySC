import logging

import numpy as np
from scipy.interpolate import BarycentricInterpolator

from .._log import warn_once
from ..mesh import Mesh2D

logger = logging.getLogger(__name__)

def pade(omega_n: np.ndarray,
			f_n: np.ndarray,
			omega: np.ndarray,
			eta:float=0.001,) -> np.ndarray:
	"""
    Perform analytical continuation using Padé approximant via continued fractions.

    This function reconstructs a real-frequency function from Matsubara frequency data
    using the Padé approximant method. The algorithm builds a continued fraction representation
    of the function and evaluates it on a user-supplied real frequency grid, shifted by a small
    broadening parameter. The continued-fraction coefficients are computed with a modified algorithm of
    Vidberg and Serene [#vidberg]_.

    :param omega_n: Matsubara frequencies (imaginary axis frequencies in energy units).
    :type omega_n: np.ndarray

    :param f_n: Function values at Matsubara frequencies, shape (N,).
    :type f_n: np.ndarray

    :param omega: Real frequencies (in energy units) at which the continued function is
                  evaluated, shape (M,). The grid does not need to be uniform.
    :type omega: np.ndarray

    :param eta: Broadening parameter (in energy units). Adds an imaginary part to the real
                frequencies: :math:`z = \\omega + i\\eta`.
                Typical values: 0.001-0.01. Default: 0.001.
    :type eta: float, optional

    :returns: Analytically continued function values at ``omega``, shape (M,).
              Complex-valued array.

    :rtype: np.ndarray

    :raises ValueError: If fewer than two Matsubara points are given.

    .. warning::
        No regularization is applied to the continued-fraction recursion. If a coefficient
        becomes exactly zero (for instance constant data, or duplicated entries in
        ``omega_n``), numpy does not raise: it emits a ``RuntimeWarning`` and the output
        contains ``nan``.

    .. [#vidberg] `H. J. Vidberg and J. W. Serene, J. Low Temp. Phys. 29, 179-192 (1977) <https://doi.org/10.1007/BF00655090>`_
    """
	N = len(omega_n)
	if N < 2:
		raise ValueError(f"At least 2 Matsubara points are required, got {N}.")

	# We only keep rows of the g matrix.
	g_prev = (f_n[0] - f_n[1:]) / ((omega_n[1:] - omega_n[0]) * 1.j * f_n[1:])
	a = np.zeros(N, dtype=complex)
	a[0] = f_n[0]
	a[1] = g_prev[0]
	for k in range(2, N):
		g = (g_prev[0] - g_prev[1:]) / ((omega_n[k:] - omega_n[k-1]) * 1.j * g_prev[1:])
		g_prev = g
		a[k] = g[0]

	# Evaluation points: the real axis shifted by the broadening.
	z = omega + complex(0, eta)

	# we only keep the previous values of A, B and P.
	A_prev = np.ones(len(omega), dtype=complex)
	B_prev= 1. + a[1] * (z - 1.j * omega_n[0])
	P = a[0] * A_prev / B_prev # P_1(z)

	# Interpolation procedure.
	for c in range(2, N):
		dz = (z - 1j * omega_n[c-1])
		A_current = 1. + a[c] * dz / A_prev
		B_current = 1. + a[c] * dz / B_prev
		P *= A_current / B_current

		# Update for next iteration.
		A_prev = A_current
		B_prev = B_current

	return P


def extrapolate_fermionic_zero_freq(mesh: Mesh2D, obj_wn: np.ndarray, n_freqs: int=4, eta: float=0.001) -> "float | np.ndarray":
	"""
	Extrapolate a fermionic function to zero frequency, using barycentric
	Lagrange interpolation over the first n_freqs Matsubara frequencies.

	.. deprecated:: 0.2.0
		The result can be numerically unstable because polynomial interpolation
		through the first Matsubara frequencies cannot represent poles near zero.

	:param mesh: The mesh defining the Matsubara frequency grid and temperature.
	:type mesh: Mesh2D
	:param obj_wn: The fermionic function to extrapolate.
	:type obj_wn: np.ndarray
	:param n_freqs: Number of Matsubara frequencies to use for
		interpolation. Defaults to 4.
	:type n_freqs: int
	:param eta: Small imaginary frequency offset for the extrapolation.
		Defaults to 0.001.
	:type eta: float
	:return: The extrapolated function value at frequency i*eta.
	:rtype: float or np.ndarray

	.. note::

		The offset eta avoids the numerical issues of evaluating exactly
		at zero frequency.
	"""
	warn_once(logger, "extrapolate_fermionic_zero_freq is deprecated and can be numerically unstable.")

	# We evaluate the first few frequencies
	indices = np.arange(n_freqs, dtype='int')
	freq_interp = (2 * indices + 1) * np.pi * mesh.T
	evaluated_data = mesh.get_specific_wn('F', obj_wn, indices)

	# We use our routine to evaluate the zero-frequency correlation function
	interpolation_object = BarycentricInterpolator(freq_interp, evaluated_data, axis=0)
	return interpolation_object(eta)
