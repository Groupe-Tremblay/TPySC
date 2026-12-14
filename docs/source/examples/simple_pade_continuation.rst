A simple Padé continuation
==========================

.. warning::

    This example plots its result with ``matplotlib``, which is not installed
    with ``tpysc``. Install it before running the script.

This example tests the Padé routine :func:`tpysc.utils.ac.pade` on reference
data. Two functions known on the Matsubara axis are continued to real
frequency and compared with the output of the original implementation of the
method. No TPSC calculation here. Download the full script:
:download:`examples/simple_pade_continuation.py <../../../examples/simple_pade_continuation.py>`.

Start by importing the modules:

.. literalinclude:: ../../../examples/simple_pade_continuation.py
    :language: python
    :lines: 1-6

The reference files are in ``tests/data/pade`` of the repository. The
script locates them from its own path, so it must be run from a checkout of
the repository:

.. literalinclude:: ../../../examples/simple_pade_continuation.py
    :language: python
    :lines: 8-10

The first case is the self-energy of a half-filled Hubbard model at
:math:`U = 6t` and :math:`\beta = 80`. The columns of the Matsubara data file are
the Matsubara frequency, then the real and imaginary parts of the function.
Continue it to a grid of 301 real frequencies with
:func:`tpysc.utils.ac.pade`, then read the expected result:

.. literalinclude:: ../../../examples/simple_pade_continuation.py
    :language: python
    :lines: 12-20

The second case is the Green's function of a cubic lattice. The files have the
same format, so the steps are the same:

.. literalinclude:: ../../../examples/simple_pade_continuation.py
    :language: python
    :lines: 22-29

Finally, plot the continuations over the expected results.
The settings used to produce the expected results are not documented, so
the two are not expected to agree exactly. The lines are the expected results and the dots are the Padé:

.. literalinclude:: ../../../examples/simple_pade_continuation.py
    :language: python
    :lines: 31-50

.. image:: simple_pade_continuation.png
    :alt: Padé continuation of the self-energy and of the Green's function, compared with the expected results.
    :width: 90%

The Padé points fall on the expected curves. For the self-energy,
:math:`\mathrm{Re}\,\Sigma(0) = U/2` and :math:`\mathrm{Im}\,\Sigma` is
quadratic near :math:`\omega = 0`, as expected for a Fermi liquid. For the
Green's function, the differences are small and appear in the real part near
the band edges.

