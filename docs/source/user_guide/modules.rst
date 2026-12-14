Modules
=======

* :doc:`mesh`: The k-grid and imaginary-time/Matsubara-frequency sampling grids
  are handled by the Mesh2D class.
* :doc:`dispersions`: Tight-binding dispersions to evaluate on a Mesh2D's
  k-grid.
* :doc:`tpsc`: TPSC calculations are handled by the ``Tpsc`` class.
* :doc:`gf`: Fermionic Green's function utilities: building Matsubara Green's
  functions, extracting the density, and transforming to real space.
* :doc:`utils`: Utilities of the ``tpysc.utils`` package: Padé analytic
  continuation of Matsubara-frequency data and the point-group symmetry of the
  k-grid.

.. toctree::
   :hidden:
   :maxdepth: 1

   mesh
   dispersions
   tpsc
   gf
   utils
