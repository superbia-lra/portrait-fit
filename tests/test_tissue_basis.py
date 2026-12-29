"""Synthetic tests for the fixed masks and the optional volume shape keys."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from portrait_fit import detail_guard, tissue_basis, tissue_guard
from portrait_fit.head import load_head


_CM = {"orbital": .05, "malar": .12, "buccal": .12, "chin_pad": .09}


@pytest.fixture(scope="module")
def h():
    return load_head()


def test_masks_are_bounded_symmetric_and_connected(h):
    fields = tissue_basis.weights(h)
    assert tuple(fields) == tuple(_CM)
    n = len(h.V)
    mirror = cKDTree(h.V).query(h.V * [-1., 1., 1.])[1]
    i, j = h.F.ravel(), np.roll(h.F, -1, axis=1).ravel()
    graph = csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    assert np.all(sum(fields.values()) <= 1.)
    for name, w in fields.items():
        assert w.shape == (n,) and np.all(np.isfinite(w)) and np.min(w) >= 0.
        assert w.max() > .8 and np.count_nonzero(w > .1) >= 20
        np.testing.assert_array_equal(w, w[mirror])
        skin = w > 0.
        count = connected_components(graph[skin][:, skin], directed=False, return_labels=False)
        assert count == (1 if name == "chin_pad" else 2)


def test_cheeks_and_nasolabial_transition_keep_support(h):
    masks = tissue_basis.weights(h)
    rows = {int(k): i for i, k in enumerate(h.ids)}

    def at(name, *ids):
        idx = [rows[k] for k in ids]
        return np.sum(masks[name][h.tri[idx]] * h.bary[idx], axis=1)

    assert np.min(at("malar", 50, 280, 101, 330, 118, 347)) > .6
    assert np.min(at("malar", 116, 345)) > .2
    assert np.min(at("buccal", 36, 266, 205, 425, 187, 411)) > .6
    assert np.min(at("buccal", 123, 352)) > .08
    # From the cheek outside the nasal wing down toward the mouth corner.
    assert np.min(masks["buccal"][[1477, 1478, 1732, 884, 1559]]) > .08
    assert masks["orbital"][140] > .9 and masks["chin_pad"][1572] > .9


def test_eye_nose_lip_and_socket_margins_stay_fixed(h):
    protected = np.isin(h.roles, ["lid", "corner", "nose", "bridge", "lip"])
    rows = (detail_guard._LIDS[0] + detail_guard._LIDS[1] + detail_guard._SKIN
            + detail_guard._LIPS + detail_guard._LIP_BORDERS)
    indices = np.r_[h.tri[protected].ravel(), np.concatenate(rows)]
    masks = sum(tissue_basis.weights(h).values())
    assert not np.any(masks[indices])
    assert not np.any(masks[[1104, 1105, 1129, 3223, 3224, 3248]])
    assert not np.any(masks[(np.abs(h.V[:, 0]) <= 1.68) & (h.V[:, 1] > -7.)])


def _edited(h):
    # Deliberately asymmetric. Neither the positions nor nearest mirror
    # matches on this edited surface can define the canonical masks.
    v = h.V.copy()
    v[:, 2] += .08 * np.exp(-np.sum((v - [-4., -2.5, 7.])**2, axis=1)/2.)
    return replace(h, V=v)


def test_masks_ignore_existing_edits_but_normals_follow_the_current_neutral(h):
    edited = _edited(h)
    beta = np.zeros(len(h.dV))
    beta[h.shape_names.index("cheek_depth")] = .7
    masks = tissue_basis.weights(edited)
    brushes = tissue_basis.sculpt(edited, beta)
    assert tuple(brushes) == tuple(_CM)
    v = edited.deform(beta)
    faces = v[h.F]
    area = np.cross(faces, np.roll(faces, -1, axis=1)).sum(axis=1)
    normal = np.zeros_like(v)
    np.add.at(normal, h.F.ravel(), np.repeat(area, 4, axis=0))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    for name, w in tissue_basis.weights(h).items():
        np.testing.assert_array_equal(masks[name], w)
        d = brushes[name]
        assert d.shape == h.V.shape and np.isfinite(d).all()
        np.testing.assert_allclose(d, normal * (w * _CM[name])[:, None], atol=1.e-13)
        assert d[w.argmax(), 2] > 0.
    # Mutating a returned array cannot affect future solves.
    masks["orbital"].fill(0.)
    assert tissue_basis.weights(h)["orbital"].max() > .9


@pytest.mark.parametrize("prior", [False, True])
def test_all_sixteen_slider_extremes_pass_strain_and_crease_guards(h, prior):
    beta = np.zeros(len(h.dV))
    if prior:
        h = _edited(h)
        beta[h.shape_names.index("cheek_depth")] = .7
    unit = np.eye(len(h.dE))
    poses = np.vstack([unit, -unit[1:], [.45, .8, .25, .15, .12]])
    directions = np.stack(list(tissue_basis.sculpt(h, beta).values()))
    for signs in product((-1., 1.), repeat=4):
        delta = np.einsum("i,ijk->jk", signs, directions)
        assert np.max(np.linalg.norm(delta, axis=1)) <= .12 + 1.e-12
        flags = tissue_guard.issues(h, beta, delta, poses)
        assert not any(flags.values()), (signs, flags)


def test_incompatible_cages_and_nonfinite_parameters_rejected(h):
    for bad in (replace(h, fingerprint="other"), replace(h, F=h.F[::-1]), replace(h, V=h.V[:-1])):
        with pytest.raises(ValueError):
            tissue_basis.weights(bad)
    with pytest.raises(ValueError):
        tissue_basis.sculpt(h, np.full(len(h.dV), np.nan))
