"""Generic mesh invariants are testable without photographs or network access."""
from collections import Counter

import numpy as np
import pytest


def template():
    from portrait_fit.head import load_head
    return load_head()


def test_head_geometry_watertight_connected_and_only_head():
    h = template()
    assert h.V.shape[1] == 3 and len(h.V) > 4000
    assert 22 < np.ptp(h.V[:, 1]) < 32
    assert h.V[:, 1].min() > -18 and h.V[:, 0].max() < 10
    assert h.F.shape[1] == 4 and len(np.unique(h.F)) == len(h.V)
    edge = Counter((int(a), int(b)) for f in h.F for a, b in zip(f, np.roll(f, -1)))
    assert all(a != b and count == edge[b, a] == 1 for (a, b), count in edge.items())
    assert h.eyes.shape == (2, 3) and h.eyes[0, 0] < 0 < h.eyes[1, 0]
    assert np.allclose(h.eyes[0] * [-1, 1, 1], h.eyes[1])
    assert 1.1 < h.eye_radius < 1.8


def test_mapping_has_semantic_positions_and_no_pupil_or_iris():
    h = template()
    assert len(h.ids) == len(set(h.ids)) >= 65 and max(h.ids) < 468
    assert len(h.roles) == len(h.confidence) == len(h.ids)
    assert np.all(h.bary >= 0) and np.allclose(h.bary.sum(axis=1), 1)
    assert h.L.shape == (len(h.ids), 3)
    np.testing.assert_allclose(h.L, np.einsum("ijk,ij->ik", h.V[h.tri], h.bary), atol=1e-6)
    xyz = dict(zip(h.ids, h.L))
    assert xyz[33][0] < -4.12 < -2.0 < xyz[133][0] < -1.35
    assert xyz[263][0] > 4.12 > 2.0 > xyz[362][0] > 1.35
    assert xyz[159][1] > xyz[145][1] and xyz[386][1] > xyz[374][1]
    assert xyz[168][1] > xyz[1][1] > xyz[2][1] > xyz[0][1] > xyz[17][1] > xyz[152][1]
    assert xyz[1][2] > xyz[168][2] and xyz[1][2] > xyz[98][2]
    assert xyz[61][0] < -2 < 2 < xyz[291][0]
    for a, b in [(33, 263), (133, 362), (61, 291), (98, 327), (172, 397), (159, 386)]:
        np.testing.assert_allclose(xyz[a] * [-1, 1, 1], xyz[b], atol=.002)


def test_linear_landmarks_stay_bound_and_identity_is_independent_of_expression():
    h = template()
    assert len(h.shape_names) == len(h.dV) >= 16
    assert len(h.expression_names) == len(h.dE) >= 3
    assert len(set(h.shape_names)) == len(h.shape_names)
    b = np.random.default_rng(2026).normal(0, .45, len(h.dV))
    e = np.linspace(.1, .4, len(h.dE))
    mesh = h.deform(b, e)
    assert np.max(np.abs(mesh-h.V)) < 2
    expected = h.L + np.einsum("i,ijk->jk", b, h.dL) + np.einsum("i,ijk->jk", e, h.dEL)
    np.testing.assert_allclose(h.anchors(mesh), expected, atol=1e-6)
    np.testing.assert_allclose(h.deform(b), h.deform(b, np.zeros_like(e)))
    assert h.eye_centers(b).shape == (2, 3)
    with pytest.raises(ValueError):
        h.deform(b * np.nan)


def test_lid_order_and_spacing_are_bound_to_surface_edges():
    h = template()
    xyz = dict(zip(h.ids, h.L))
    # Relative to the corners, not the iris center. The middle landmarks
    # do not occupy exactly the same horizontal fraction on both eyelids.
    def part(mp):
        return (xyz[mp][0] - xyz[33][0]) / (xyz[133][0] - xyz[33][0])
    assert .16 < part(160) < .27 and .35 < part(159) < .45
    assert .22 < part(144) < .315 and .42 < part(145) < .49
    assert part(157) > .755 and part(154) > .765
    assert .49 < xyz[4][1]-xyz[1][1] < .86
    tri = {tuple(sorted(f)) for f in np.vstack([h.F[:,[0,1,2]],h.F[:,[0,2,3]]])}
    assert all(tuple(sorted(t)) in tri for t in h.tri)
    assert (np.count_nonzero(h.bary,axis=1) > 1).sum() >= 14


def test_modified_topology_or_mapping_refused(tmp_path):
    from portrait_fit.head import load_head, HEAD_PATH
    with np.load(HEAD_PATH, allow_pickle=False) as archive:
        values = dict(archive)
    for k in ("F", "ids", "tri", "bary"):
        bad = values[k].copy()
        bad[[0, 2]] = bad[[2, 0]]
        if k == "bary":
            bad[1, 0] = -1
        altered = tmp_path / (k + ".npz")
        np.savez(altered, **(values | {k: bad}))
        with pytest.raises(ValueError):
            load_head(altered)


def test_local_features_move_relative_to_neighbors_and_preserve_eyeball_centers():
    h = template()
    def field(name):
        idx = h.shape_names.index(name)
        return dict(zip(h.ids, h.dL[idx]))
    arch = field("upper_lid_arch")
    assert arch[158][1] > .11 and abs(arch[153][1]) < .035
    assert abs(arch[158][1]-arch[385][1]) < .0001
    assert abs(arch[33][1]) < .02 and abs(arch[133][1]) < .02
    assert np.max(abs(h.d_eyes[h.shape_names.index("upper_lid_arch")])) < .002
    nose = field("alar_level")
    assert nose[64][1]-nose[1][1] > .14
    lip = field("lip_corner_curve")
    assert lip[61][1]-lip[13][1] > .15
    assert abs(lip[13][1]-lip[14][1]) < .004
    assert (field("eye_opening")[159][1]-field("eye_opening")[145][1]) > .25


def test_unit_controls_produce_regular_surface_and_apertures():
    h = template()
    def cross(v):
        return np.cross(v[h.F[:,2]]-v[h.F[:,0]],v[h.F[:,3]]-v[h.F[:,1]])
    nf = cross(h.V)
    for i in range(len(h.dV)):
        for sign in (-1., 1.):
            b = np.eye(len(h.dV))[i]*sign
            m = h.deform(b)
            assert np.min(np.sum(cross(m)*nf,axis=1)) > 0., h.shape_names[i]
            p = dict(zip(h.ids, h.anchors(m)))
            assert p[159][1]-p[145][1] > .47
            assert p[13][1] > p[14][1]


def test_isolated_face_reversal_and_lid_collapse_are_detected():
    h = template()
    assert h.surface_issues(h.V)=={"reversed_quads":0, "closed_lids":0, "inverted_lips":0}
    V = h.V.copy()
    f = h.F[0]
    V[f[0]], V[f[2]] = V[f[2]].copy(), V[f[0]].copy()
    assert h.surface_issues(V)["reversed_quads"] > 0
    beta = np.zeros(len(h.dV))
    beta[h.shape_names.index("eye_opening")] = -5.
    assert h.surface_issues(h.deform(beta))["closed_lids"]==2

