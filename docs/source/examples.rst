.. examples

Examples
========

A simple calculation
---------------------

This example walks through a minimal TPSC calculation, from setting up the
mesh to writing out the results. Download the full script:
:download:`examples/simple_calculation.py <../../examples/simple_calculation.py>`.

Start by importing ``tpysc`` and, optionally, enabling console logging to
print the progress as the calculation runs:

.. literalinclude:: ../../examples/simple_calculation.py
    :language: python
    :lines: 1-5

Group the TPSC input parameters into three dictionaries: the mesh
(temperature, k-grid resolution and intermediate-representation settings),
the tight-binding dispersion (hopping amplitudes), and the TPSC parameters
themselves (interaction strength and filling):

.. literalinclude:: ../../examples/simple_calculation.py
    :language: python
    :lines: 7-24

Build the mesh and dispersion from those dictionaries: the mesh sets up
the k-grid and the imaginary-time/Matsubara-frequency sampling grids, and
the dispersion evaluates the band energy on it:

.. literalinclude:: ../../examples/simple_calculation.py
    :language: python
    :lines: 26-27

Create a :class:`tpysc.Tpsc` solver from the mesh and dispersion, and run
it:

.. literalinclude:: ../../examples/simple_calculation.py
    :language: python
    :lines: 29-30

Finally, print the solver for a quick summary and write its results to a
JSON file for later post-processing:

.. literalinclude:: ../../examples/simple_calculation.py
    :language: python
    :lines: 32-33
