from abc import ABC, abstractmethod

import numpy as np


class Symmetry(ABC):
    """
    Abstract base class for the point-group symmetry of a 2D k-grid.

    This class cannot be instantiated. Use a child class that implements the
    abstract methods, such as :class:`C4v`.

    The k-grid has ``nk_x * nk_y`` points, with k = 2*pi*i/nk and Gamma at
    index 0 along each axis. A child class defines the irreducible wedge of
    the grid and implements the validation of the mesh size, ``reduce`` and
    ``expand``.

    :ivar nk_x: Number of k-points along the first axis.
    :vartype nk_x: int
    :ivar nk_y: Number of k-points along the second axis.
    :vartype nk_y: int
    :ivar nk: Total number of k-points (nk_x * nk_y).
    :vartype nk: int
    :ivar wedge_ix: Indices along the first axis of the wedge points.
    :vartype wedge_ix: np.ndarray
    :ivar wedge_iy: Indices along the second axis of the wedge points.
    :vartype wedge_iy: np.ndarray
    :ivar multiplicity: Number of full-grid points equivalent to each wedge
        point.
    :vartype multiplicity: np.ndarray
    """
    def __init__(self, nk_x: int, nk_y: int) -> None:
        """
        Store the mesh size, validate it, and build the wedge.

        :param nk_x: Number of k-points along the first axis.
        :type nk_x: int
        :param nk_y: Number of k-points along the second axis.
        :type nk_y: int
        :raises ValueError: If the mesh size is not valid for the symmetry
            (raised by the child's ``_validate``).
        """
        self.nk_x = nk_x
        self.nk_y = nk_y
        self.nk = nk_x * nk_y
        self._validate()
        self.wedge_ix, self.wedge_iy, self.multiplicity = self._build_wedge()

    @abstractmethod
    def _validate(self) -> None:
        """
        Check that ``nk_x`` and ``nk_y`` are valid for this symmetry.

        :raises ValueError: If the mesh size is not valid.
        """

    @abstractmethod
    def _build_wedge(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the irreducible wedge of the grid.

        :return: The wedge indices along the first axis, along the second
            axis, and the multiplicity of each wedge point.
        :rtype: tuple[np.ndarray, np.ndarray, np.ndarray]
        """

    @abstractmethod
    def reduce(self,
               array: np.ndarray,
               axes: tuple[int, int] = (-1, -2)
               ) -> np.ndarray:
        """
        Restrict an array defined on the full k-grid to the wedge points.

        :param array: Array defined on the full grid.
        :type array: np.ndarray
        :param axes: The axes of ``array`` that run over kx and ky, in that
            order. The default matches ``Mesh2D``, where k-space arrays are
            indexed ``[..., iy, ix]``.
        :type axes: tuple[int, int]
        :return: The array evaluated at the wedge points. The two k axes are
            replaced by a single axis of length ``len(wedge_ix)``, placed at
            the position of the lower-numbered k axis.
        :rtype: np.ndarray
        """

    @abstractmethod
    def expand(self,
               values: np.ndarray,
               axes: tuple[int, int] = (-1, -2)
               ) -> np.ndarray:
        """
        Rebuild an array on the full k-grid from its values on the wedge.

        :param values: Array evaluated at the wedge points.
        :type values: np.ndarray
        :param axes: The axes of the output that run over kx and ky, in that
            order. The default matches ``Mesh2D``, where k-space arrays are
            indexed ``[..., iy, ix]``.
        :type axes: tuple[int, int]
        :return: The array on the full grid.
        :rtype: np.ndarray
        """


class C4v(Symmetry):
    """
    C4v symmetry (square lattice) of a 2D k-grid.

    The irreducible wedge is :math:`0 \\le k_y \\le k_x \\le \\pi`. The mesh must be
    square and have an even number of points per axis. The wedge attributes
    (``wedge_ix``, ``wedge_iy`` and ``multiplicity``) are described in
    :class:`Symmetry`.

    :param nk_x: Number of k-points along the first axis.
    :type nk_x: int
    :param nk_y: Number of k-points along the second axis.
    :type nk_y: int
    :raises ValueError: If ``nk_x != nk_y`` or if ``nk_x`` is odd.
    """
    def _validate(self) -> None:
        """
        Check that the mesh is square and has an even number of points.

        :raises ValueError: If ``nk_x != nk_y`` or if ``nk_x`` is odd.
        """
        if self.nk_x != self.nk_y:
            raise ValueError(
                f"C4v requires a square mesh, got nk_x={self.nk_x} and "
                f"nk_y={self.nk_y}."
            )
        if self.nk_x % 2 != 0:
            raise ValueError(
                f"C4v requires an even number of k-points, got "
                f"nk_x={self.nk_x}."
            )

    def _build_wedge(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the wedge 0 <= iy <= ix <= nk/2 and the size of the orbit of
        each of its points under C4v on the periodic grid.

        :return: The wedge indices along the first axis, along the second
            axis, and the multiplicity of each wedge point.
        :rtype: tuple[np.ndarray, np.ndarray, np.ndarray]
        """
        half = self.nk_x // 2
        ix, iy = np.tril_indices(half + 1)

        # Generic points have 8 images, points on a mirror line have 4.
        multiplicity = np.full(ix.shape, 8)
        multiplicity[(iy == 0) | (iy == ix) | (ix == half)] = 4
        # High-symmetry points: Gamma, M and X.
        multiplicity[(ix == 0) & (iy == 0)] = 1
        multiplicity[(ix == half) & (iy == half)] = 1
        multiplicity[(ix == half) & (iy == 0)] = 2
        return ix, iy, multiplicity

    def reduce(self,
               array: np.ndarray,
               axes: tuple[int, int] = (-1, -2)
               ) -> np.ndarray:
        """
        Restrict an array defined on the full k-grid to the wedge points.

        :param array: Array defined on the full grid.
        :type array: np.ndarray
        :param axes: The axes of ``array`` that run over kx and ky, in that
            order. The default matches ``Mesh2D``, where k-space arrays are
            indexed ``[..., iy, ix]``.
        :type axes: tuple[int, int]
        :return: The array evaluated at the wedge points. The two k axes are
            replaced by a single axis of length ``len(wedge_ix)``, placed at
            the position of the lower-numbered k axis.
        :rtype: np.ndarray
        :raises ValueError: If ``array`` has fewer than 2 dimensions, if
            ``axes`` are out of range or refer to the same axis, or if the k
            axes do not match the mesh size.
        """
        if array.ndim < 2:
            raise ValueError(
                f"Expected an array with at least 2 dimensions, got "
                f"{array.ndim}."
            )
        if not all(-array.ndim <= axis < array.ndim for axis in axes):
            raise ValueError(
                f"Axes {axes} are out of range for an array with "
                f"{array.ndim} dimensions."
            )
        axis_x, axis_y = (axis % array.ndim for axis in axes)
        if axis_x == axis_y:
            raise ValueError(f"Axes {axes} refer to the same axis.")
        if array.shape[axis_x] != self.nk_x or array.shape[axis_y] != self.nk_y:
            raise ValueError(
                f"Axes {axes} have lengths {array.shape[axis_x]} and "
                f"{array.shape[axis_y]}, expected {self.nk_x} and {self.nk_y}."
            )
        moved = np.moveaxis(array, (axis_x, axis_y), (0, 1))
        reduced = moved[self.wedge_ix, self.wedge_iy]
        return np.moveaxis(reduced, 0, min(axis_x, axis_y))

    def expand(self,
               values: np.ndarray,
               axes: tuple[int, int] = (-1, -2)
               ) -> np.ndarray:
        """
        Rebuild an array on the full k-grid from its values on the wedge.

        This is the inverse of :meth:`reduce`: ``values`` has a single wedge
        axis, at the position of the lower-numbered k axis of the output.

        :param values: Array evaluated at the wedge points.
        :type values: np.ndarray
        :param axes: The axes of the output that run over kx and ky, in that
            order. The default matches ``Mesh2D``, where k-space arrays are
            indexed ``[..., iy, ix]``.
        :type axes: tuple[int, int]
        :return: The array on the full grid, with ``values.ndim + 1``
            dimensions.
        :rtype: np.ndarray
        :raises ValueError: If ``values`` has no dimension, if ``axes`` are
            out of range or refer to the same axis, or if the wedge axis does
            not match the wedge size.
        """
        ndim = values.ndim + 1
        if values.ndim < 1:
            raise ValueError("Expected an array with at least 1 dimension.")
        if not all(-ndim <= axis < ndim for axis in axes):
            raise ValueError(
                f"Axes {axes} are out of range for an output with {ndim} "
                f"dimensions."
            )
        axis_x, axis_y = (axis % ndim for axis in axes)
        if axis_x == axis_y:
            raise ValueError(f"Axes {axes} refer to the same axis.")
        wedge_axis = min(axis_x, axis_y)
        if values.shape[wedge_axis] != len(self.wedge_ix):
            raise ValueError(
                f"Axis {wedge_axis} has length {values.shape[wedge_axis]}, "
                f"expected the wedge size {len(self.wedge_ix)}."
            )

        values = np.moveaxis(values, wedge_axis, -1)

        # Fill the quadrant 0 <= iy, ix <= nk/2 by reflecting the wedge across
        # the diagonal.
        half = self.nk_x // 2
        quadrant = np.empty(values.shape[:-1] + (half + 1, half + 1),
                            dtype=values.dtype)
        quadrant[..., self.wedge_iy, self.wedge_ix] = values
        quadrant[..., self.wedge_ix, self.wedge_iy] = values

        # Reflect the quadrant along each axis. Indices nk/2+1 .. nk-1 mirror
        # indices nk/2-1 .. 1, so the edges at 0 and nk/2 are not repeated.
        full = np.concatenate(
            [quadrant, quadrant[..., 1:half, :][..., ::-1, :]], axis=-2)
        full = np.concatenate([full, full[..., 1:half][..., ::-1]], axis=-1)
        return np.moveaxis(full, (-1, -2), (axis_x, axis_y))
