Symmetry
========

Point-group symmetry of the k-grid. The classes find the irreducible wedge of
the Brillouin zone, restrict an array to the wedge points with ``reduce`` and
rebuild the full k-grid with ``expand``. Designed to reduce costly
operations, such as the Padé continuation, by using a fraction of the k-points.

``Symmetry`` is an abstract base class that defines the interface. ``C4v``
inherits from it and implements it for the square lattice.

.. autoclass:: tpysc.utils.symmetry.Symmetry
    :members:
    :special-members: __init__

.. autoclass:: tpysc.utils.symmetry.C4v
    :members:
    :show-inheritance:
