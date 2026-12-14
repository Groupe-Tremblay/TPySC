The spectral weight from a Padé continuation
============================================

.. warning::

    This example plots its result with ``matplotlib``, which is not installed
    with ``tpysc``. Install it before running the script.

This example computes the spectral function at zero frequency from a TPSC calculation. The self-energy is
continued from Matsubara to real frequency with a Padé approximant. Download the full script:
:download:`examples/pade_spectral_weight.py <../../../examples/pade_spectral_weight.py>`.

Start by importing the modules. Besides ``tpysc``, the example uses the Padé
routine :func:`tpysc.utils.ac.pade` and the :class:`~tpysc.utils.symmetry.C4v` symmetry of the square
lattice:

.. literalinclude:: ../../../examples/pade_spectral_weight.py
    :language: python
    :lines: 1-6

We do a smiliar calculation as we did in
:doc:`simple_calculation`. Here the filling is below one electron per site and the
second-neighbour hopping is nonzero, so the Fermi surface is not nested:

.. literalinclude:: ../../../examples/pade_spectral_weight.py
    :language: python
    :lines: 8-31

.. note::

    At half filling with nearest-neighbour hopping only, the Fermi surface is
    perfectly nested. For the numbers of Matsubara frequencies we tried, the
    Padé continuation then gave negative spectral weight on the Fermi surface
    at zero frequency, which is unphysical. This is why the example is doped.

Choose the settings of the analytic continuation. ``N_MATSUBARA`` is the
number of Matsubara frequencies given to the Padé, ``ETA`` is the broadening
of the real frequency :math:`\omega + i\eta`, and ``OMEGA`` lists the real
frequencies at which the continuation is evaluated. The Fermi surface is at
:math:`\omega = 0`.

.. literalinclude:: ../../../examples/pade_spectral_weight.py
    :language: python
    :lines: 33-36

.. danger::

    The number of Matsubara frequencies is not a convergence parameter. The
    Padé amplifies the numerical noise of its input, so the result changes
    with ``N_MATSUBARA`` and does not converge as it grows. A larger value is
    not more accurate, and it can return unphysical results such as negative
    spectral weight. Compare several values of ``N_MATSUBARA`` before trusting
    a result.

We do the continuation on the self-energy rather than on the Green's
function because it is more stable. Evaluate the self-energy on the first ``N_MATSUBARA``
consecutive fermionic frequencies with
:meth:`tpysc.Mesh2D.get_specific_wn`. The result has shape
``(N_MATSUBARA, nk1, nk2)``:

.. literalinclude:: ../../../examples/pade_spectral_weight.py
    :language: python
    :lines: 38-40

The self-energy has the symmetry of the square lattice, so the continuation
only needs the points of the irreducible wedge of the Brillouin zone, a
triangle holding about an eighth of the k-grid. :meth:`C4v.reduce <tpysc.utils.symmetry.C4v.reduce>` keeps those
points, :func:`tpysc.utils.ac.pade` is called once per wedge point, and
:meth:`C4v.expand <tpysc.utils.symmetry.C4v.expand>` rebuilds the full k-grid. The mesh must be square with an even
number of k-points per direction:

.. literalinclude:: ../../../examples/pade_spectral_weight.py
    :language: python
    :lines: 42-49

With the real-frequency self-energy, rebuild the Green's function
:math:`G(k, \omega) = 1 / (\omega + i\eta - \epsilon_k + \mu - \Sigma(k, \omega))`
and compute the spectral function :math:`A(k, \omega) = -2\,\mathrm{Im}\,G(k, \omega)`:

.. literalinclude:: ../../../examples/pade_spectral_weight.py
    :language: python
    :lines: 51-53

Finally, plot the spectral function over the full Brillouin zone:

.. literalinclude:: ../../../examples/pade_spectral_weight.py
    :language: python
    :lines: 55-61

.. image:: pade_spectral_weight.png
    :alt: Spectral function at zero frequency over the Brillouin zone, with the Fermi surface as a bright closed line.
    :width: 70%
