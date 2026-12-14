import numpy as np
import pytest
from tpysc.dispersions import calcDispersion2DSquare
from tpysc.mesh import Mesh2D
from tpysc.utils.symmetry import C4v

NK_VALUES = [2, 4, 16]


def c4v_symmetric_array(nk: int) -> np.ndarray:
    """
    Build a C4v-symmetric array on an ``nk x nk`` grid, indexed ``[iy, ix]``
    like the k-space arrays of :class:`~tpysc.mesh.Mesh2D`.

    :param nk: Number of k-points per axis.
    :type nk: int
    :return: A real array that is not constant, symmetric under C4v.
    :rtype: np.ndarray
    """
    k1, k2 = np.meshgrid(np.arange(nk) / nk, np.arange(nk) / nk)
    cos1, cos2 = np.cos(2 * np.pi * k1), np.cos(2 * np.pi * k2)
    return cos1 + cos2 + 0.3 * cos1 * cos2 + 0.1 * (np.cos(4 * np.pi * k1) + np.cos(4 * np.pi * k2))


def test_non_square_mesh_raises() -> None:
    """
    C4v has no rectangular fallback: ``nk_x != nk_y`` is rejected.
    """
    with pytest.raises(ValueError, match="square mesh"):
        C4v(8, 6)


@pytest.mark.parametrize("nk", NK_VALUES)
def test_wedge_size(nk: int) -> None:
    """
    The wedge ``0 <= iy <= ix <= nk/2`` holds ``(nk/2 + 1)(nk/2 + 2)/2``
    points, and ``nk`` and ``nk_x`` are stored as given.
    """
    sym = C4v(nk, nk)
    half = nk // 2

    assert (sym.nk_x, sym.nk_y, sym.nk) == (nk, nk, nk * nk)
    assert len(sym.wedge_ix) == len(sym.wedge_iy) == len(sym.multiplicity)
    assert len(sym.wedge_ix) == (half + 1) * (half + 2) // 2


@pytest.mark.parametrize("nk", NK_VALUES)
def test_wedge_points_are_in_the_wedge(nk: int) -> None:
    """
    Every wedge point satisfies ``0 <= iy <= ix <= nk/2``, and there are no
    duplicates.
    """
    sym = C4v(nk, nk)

    assert np.all(sym.wedge_iy >= 0)
    assert np.all(sym.wedge_iy <= sym.wedge_ix)
    assert np.all(sym.wedge_ix <= nk // 2)
    assert len(set(zip(sym.wedge_ix.tolist(), sym.wedge_iy.tolist()))) == len(sym.wedge_ix)


@pytest.mark.parametrize("nk", NK_VALUES)
def test_multiplicities_sum_to_mesh_size(nk: int) -> None:
    """
    The orbits of the wedge points tile the whole grid exactly once.
    """
    sym = C4v(nk, nk)

    assert sym.multiplicity.sum() == nk * nk


@pytest.mark.parametrize("nk", NK_VALUES)
def test_high_symmetry_point_multiplicities(nk: int) -> None:
    """
    Gamma and M are alone in their orbit, X has two images, and a generic
    point on a mirror line has four.
    """
    sym = C4v(nk, nk)
    half = nk // 2
    multiplicity = dict(zip(zip(sym.wedge_ix.tolist(), sym.wedge_iy.tolist()), sym.multiplicity.tolist()))

    assert multiplicity[(0, 0)] == 1
    assert multiplicity[(half, half)] == 1
    assert multiplicity[(half, 0)] == 2
    if nk >= 4:
        assert multiplicity[(1, 0)] == 4


@pytest.mark.parametrize("nk", NK_VALUES)
def test_multiplicities_match_expand(nk: int) -> None:
    """
    Expanding the wedge position of each point and counting how many grid
    points received it gives back the multiplicities. This checks the
    multiplicities against an independent computation.
    """
    sym = C4v(nk, nk)
    expanded = sym.expand(np.arange(len(sym.wedge_ix)))

    np.testing.assert_array_equal(np.bincount(expanded.ravel()), sym.multiplicity)


@pytest.mark.parametrize("nk", NK_VALUES)
def test_round_trip_symmetric_array(nk: int) -> None:
    """
    ``expand(reduce(a)) == a`` for a C4v-symmetric array, both for a plain
    2D array and with a leading (frequency) axis, as in ``(n_freq, nk, nk)``.
    """
    sym = C4v(nk, nk)
    array = c4v_symmetric_array(nk)
    stacked = np.stack([array, 2 * array, -array + 1j * array])

    np.testing.assert_allclose(sym.expand(sym.reduce(array)), array, rtol=0., atol=1e-14)
    np.testing.assert_allclose(sym.expand(sym.reduce(stacked)), stacked, rtol=0., atol=1e-14)


def test_round_trip_dispersion(mesh_nk1_16: Mesh2D) -> None:
    """
    The dispersion of the square lattice, with next-neighbour hoppings, is
    C4v-symmetric, so it survives ``expand(reduce(.))``. This also fixes the
    ``[iy, ix]`` layout to the one of :class:`~tpysc.mesh.Mesh2D`.
    """
    sym = C4v(mesh_nk1_16.nk1, mesh_nk1_16.nk2)
    eps = calcDispersion2DSquare(mesh_nk1_16, t=1., tp=0.3, tpp=0.1)

    np.testing.assert_allclose(sym.expand(sym.reduce(eps)), eps, rtol=0., atol=1e-14)


def test_reduce_axes_order() -> None:
    """
    ``axes`` lists the kx axis first. The transpose of an ``[iy, ix]`` array
    is indexed ``[ix, iy]``, so it is read with ``axes=(0, 1)`` and gives the
    same result as the original with the default axes. Reading it with the
    default axes instead gives the transposed values.
    """
    sym = C4v(8, 8)
    iy, ix = np.indices((8, 8))
    array = 10 * ix + iy

    np.testing.assert_array_equal(sym.reduce(array.T, axes=(0, 1)), sym.reduce(array))
    np.testing.assert_array_equal(sym.reduce(array.T), 10 * sym.wedge_iy + sym.wedge_ix)


@pytest.mark.parametrize("axes", [(-1, -2), (0, 1), (1, 0), (0, 2), (1, 2), (2, 1)])
def test_expand_inverts_reduce_for_any_axes(axes: tuple[int, int]) -> None:
    """
    For a 3D output with one extra axis, ``reduce(expand(v, axes), axes)``
    returns ``v``. The wedge axis of ``v`` sits where the lower-numbered of
    the two k axes is.
    """
    sym = C4v(8, 8)
    values = np.random.default_rng(0).normal(size=(len(sym.wedge_ix), 3))
    values = np.moveaxis(values, 0, min(axis % 3 for axis in axes))

    expanded = sym.expand(values, axes=axes)

    assert expanded.shape[axes[0]] == expanded.shape[axes[1]] == 8
    np.testing.assert_array_equal(sym.reduce(expanded, axes=axes), values)


def test_expand_extra_axis_values_are_independent() -> None:
    """
    Each slice along the extra axis is expanded on its own.
    """
    sym = C4v(8, 8)
    rng = np.random.default_rng(1)
    values = rng.normal(size=(3, len(sym.wedge_ix)))

    expanded = sym.expand(values)

    for i in range(3):
        np.testing.assert_array_equal(expanded[i], sym.expand(values[i]))


@pytest.mark.parametrize("array, axes, message", [
    (np.array(1.), (-1, -2), "at least 2 dimensions"),
    (np.zeros(4), (-1, -2), "at least 2 dimensions"),
    (np.zeros((4, 4)), (0, 5), "out of range"),
    (np.zeros((4, 4)), (-1, -3), "out of range"),
    (np.zeros((4, 4)), (0, 0), "same axis"),
    (np.zeros((4, 4)), (0, -2), "same axis"),
    (np.zeros((4, 5)), (-1, -2), "expected 4 and 4"),
    (np.zeros((5, 4, 4)), (0, 1), "expected 4 and 4"),
])
def test_reduce_rejects_bad_input(array: np.ndarray, axes: tuple[int, int], message: str) -> None:
    """
    ``reduce`` raises a ``ValueError`` for arrays with too few dimensions,
    invalid or repeated axes, and k axes of the wrong length.
    """
    with pytest.raises(ValueError, match=message):
        C4v(4, 4).reduce(array, axes=axes)


@pytest.mark.parametrize("values, axes, message", [
    (np.array(1.), (-1, -2), "at least 1 dimension"),
    (np.zeros(6), (0, 5), "out of range"),
    (np.zeros(6), (0, 0), "same axis"),
    (np.zeros(6), (0, -2), "same axis"),
    (np.zeros(7), (-1, -2), "wedge size 6"),
])
def test_expand_rejects_bad_input(values: np.ndarray, axes: tuple[int, int], message: str) -> None:
    """
    ``expand`` raises a ``ValueError`` for 0-d input, invalid or repeated
    axes, and a wedge axis of the wrong length. The wedge of a 4x4 mesh has
    six points.
    """
    with pytest.raises(ValueError, match=message):
        C4v(4, 4).expand(values, axes=axes)
