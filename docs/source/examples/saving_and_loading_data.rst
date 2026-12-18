Saving and loading data
=======================

.. warning::

    These examples require ``h5py``, which ``tpysc`` does not install. Please install
    it before running the scripts.

``tpysc`` returns NumPy arrays and lets you choose the file format. These
examples use HDF5.

Basic saving and loading
------------------------

This example saves a TPSC calculation, then reloads its self-energy and
evaluates it at a new Matsubara frequency. Download the full script:
:download:`examples/save_and_load.py <../../../examples/save_and_load.py>`.

Set-up
~~~~~~

Import the modules:

.. literalinclude:: ../../../examples/save_and_load.py
    :language: python
    :lines: 1-4

Run a TPSC calculation, as in :doc:`simple_calculation`:

.. literalinclude:: ../../../examples/save_and_load.py
    :language: python
    :lines: 6-29

Saving
~~~~~~

Store the parameters and main results as attributes, and the self-energy as a
dataset. HDF5 files written with ``h5py`` hold complex arrays directly. Always
save the mesh parameters: they determine the momentum and frequency grids on
which we sample the self-energy.

.. literalinclude:: ../../../examples/save_and_load.py
    :language: python
    :lines: 31-38

An HDF5 file is organized like a small file system: groups act as folders,
datasets hold arrays, and attributes attach metadata (like parameters)
to a group. The loop creates one group per parameter dictionary (``mesh``,
``dispersion`` and ``tpsc``) and copies its entries into the group's
attributes; the ``results`` group receives the main results the same way.
Assigning an array to ``file["self_energy"]`` creates a dataset.

Loading
~~~~~~~

Rebuild the mesh from its saved parameters and load the self-energy:

.. literalinclude:: ../../../examples/save_and_load.py
    :language: python
    :lines: 40-43

The rebuilt mesh can evaluate the self-energy at any Matsubara frequency,
even one absent from the saved dataset. Call
:meth:`tpysc.Mesh2D.get_specific_wn` to evaluate it at :math:`n = 10`, then
print its value at :math:`\mathbf{k} = (\pi, 0)`:

.. literalinclude:: ../../../examples/save_and_load.py
    :language: python
    :lines: 45-49

Saving using symmetries
-----------------------

On a square lattice, symmetry can shrink the file: the irreducible wedge of the
Brillouin zone determines the full k-grid. This example saves a dispersion both
ways, as a full array and as its wedge. Download the full script:
:download:`examples/save_with_symmetry.py <../../../examples/save_with_symmetry.py>`.

Import the modules and compute a dispersion:

.. literalinclude:: ../../../examples/save_with_symmetry.py
    :language: python
    :lines: 1-9

Extract the wedge with the ``reduce`` method of
:class:`tpysc.utils.symmetry.C4v`, and save it beside the full array:

.. literalinclude:: ../../../examples/save_with_symmetry.py
    :language: python
    :lines: 11-15

Load both arrays, then rebuild the full k-grid from the wedge with ``expand``:

.. literalinclude:: ../../../examples/save_with_symmetry.py
    :language: python
    :lines: 17-21

The wedge holds 561 values instead of 4096, and the rebuilt array matches the
original:

.. literalinclude:: ../../../examples/save_with_symmetry.py
    :language: python
    :lines: 23-25
