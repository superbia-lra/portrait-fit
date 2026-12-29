"""Soft-tissue layers must move the intended landmarks without inventing depth."""
from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.spatial import cKDTree

from portrait_fit import soft, tissue_basis
from portrait_fit.head import load_head
from test_detail import fixture


@pytest.fixture(scope="module")
def h():
    return load_head()


def shape(h, part, x=0., y=0., z=0.):
    field = np.tile(np.array([x, y, z]), (len(h.V), 1))
    field[:, 0] *= np.sign(h.V[:, 0])
    return tissue_basis.weights(h)[part][:, None] * field


def solve(h, target, angles=(0, -19, 18), change=None, **options):
    rows, beta, views = fixture(h, h.anchors(target), angles, **options)
    if change:
        change(rows, views)
    before = deepcopy((rows, views))
    data = soft.compute(h, rows, beta, views)
    assert before == (rows, views)
    data = json.loads(json.dumps(data, allow_nan=False))
    solution = {"tissue": data}
    out = soft.offset(h, solution)
    parts = soft.components(h, solution)
    assert set(parts) == set(data["parts"])
    assert bool(np.any(out)) == data["applied"] == bool(parts)
    assert np.allclose(out, sum(parts.values()))
    assert np.isfinite(out).all() and np.max(np.linalg.norm(out, axis=1)) <= .180001
    assert np.array_equal(out[h.tri[np.isin(h.roles, ("nose","lid","lip","corner","bridge"))]],
                          np.zeros_like(out[h.tri[np.isin(h.roles, ("nose","lid","lip","corner","bridge"))]]))
    return out, data


@pytest.mark.parametrize("part", ["malar", "buccal"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_recover_personal_shape_and_mirror(h, part, sign):
    target = shape(h, part, .105*sign, -.085*sign)
    out, data = solve(h, target)
    assert part in data["parts"]
    assert not data["regions"][part]["depth"]
    assert np.sum(target*out) > .22*np.sum(target**2)
    assert np.linalg.norm(h.anchors(target-out)) < .80*np.linalg.norm(h.anchors(target))
    mirror = cKDTree(h.V).query(h.V*[-1,1,1])[1]
    np.testing.assert_allclose(out[mirror], out*[-1,1,1], atol=1.e-7)
    assert not np.any(out[:, 2])
    if part == "malar":
        assert "orbital" in data["parts"]
        assert data["regions"]["orbital"]["reason"] == "indirect"
        assert data["regions"]["orbital"]["peak_mm"] <= .6


def test_opposite_anchors_and_expression_do_not_create_a_new_face(h):
    d = shape(h, "malar", x=.095, y=.05)
    for angles in ((), (7,)):
        assert not solve(h, d, angles)[0].any()
    assert not solve(h, d*0)[0].any()
    assert not solve(h, d, (0, -15, 20), expr=[.23, 1., .5, 0., 0.])[0].any()
    assert not solve(h, d, groups=["burst", "burst", "burst"], angles=(0, 1, 2))[0].any()
    assert not solve(h, np.where((h.V[:,0]>0)[:,None], d, 0.))[0].any()
    def masked(rows, views):
        for row in rows:
            for i in h.ids[h.roles == "cheek"]:
                row["weights"][i] = 0
    assert not solve(h, d, change=masked)[0].any()


def test_unknown_groups_allow_only_a_conservative_flat_guess(h):
    d = shape(h, "malar", x=.14, y=-.075, z=.085)
    out, data = solve(h, d, (0, -29, 26), groups=["unknown"]*3)
    assert "malar" in data["parts"] and data["regions"]["malar"]["reason"] == "single_session"
    assert np.linalg.norm(out, axis=1).max() <= .06501
    assert not np.any(out[:,2])


def test_one_mark_or_one_group_cannot_force_a_face(h):
    def one_mark(rows, views):
        for row in rows:
            for k, sign in ((118, -1.), (347, 1.)):
                row["xy"][k][0] += sign*8
    assert not solve(h, np.zeros_like(h.V), change=one_mark)[0].any()

    def contradiction(rows, views):
        for row in rows[1:]:
            for k, x in zip(h.ids, h.L[:,0]):
                if k in h.ids[h.roles == "cheek"]:
                    row["xy"][k][0] -= 5*np.sign(x)
    out, data = solve(h, shape(h,"malar",x=.13), (2,0), change=contradiction)
    assert not out.any()


def test_scale_rotation_and_crop_residuals_are_not_morphology(h):
    def drift(rows, views):
        for r in rows:
            p = np.asarray(r["xy"])
            p = (p - 500.) @ np.array([[1.021,.014],[-.014,1.021]]) + [502.,498.]
            r.update(xy=p.tolist())
    assert not solve(h, np.zeros_like(h.V), change=drift)[0].any()


def test_needs_repeated_independent_slant_for_depth(h):
    d = shape(h, "malar", z=.135)
    for angles in ((0, 5, -3), (0, 1, 44), (0, 3, -39)):
        out, data = solve(h, d, angles)
        assert not data["regions"]["malar"]["depth"]
        assert np.max(abs(out[:, 2])) == 0.
    out, data = solve(h, d, (0, -37, 37, -29, 29))
    assert data["regions"]["malar"]["depth"]
    assert out[:,2].max() > .027
    assert np.linalg.norm(h.anchors(d-out)) < np.linalg.norm(h.anchors(d))


def test_chin_pad_cannot_be_inferred_from_a_single_frontal_chin(h):
    d = shape(h,"chin_pad", z=-.11)
    out, data = solve(h, d, (0, 7, 10))
    assert not np.any(out[:,2])
    out, data = solve(h, d, (0, -39, 39, -33, 33))
    assert data["regions"]["chin_pad"]["depth"]
    assert out[:,2].min() < -.023


def test_corrupt_or_missing_tissue_is_detected(h):
    d = shape(h, "malar", x=-.13)
    _, rec = solve(h, d)
    assert not soft.offset(h, {}).any()
    assert not soft.components(h, {})
    for key, value in (("topology","bad"),("schema","edit"),("parts",{}),("applied",False)):
        with pytest.raises(ValueError):
            soft.offset(h, {"tissue":dict(rec,**{key:value})})
    for key, value in (("indices",[-1]),("indices",[0,0]),("offsets",[[np.nan]*3])):
        copy = deepcopy(rec)
        copy["parts"]["malar"][key] = value
        with pytest.raises(ValueError):
            soft.offset(h, {"tissue":copy})
    for bad in (None, {"parts":[]}, {"schema":"tissue-1"}):
        with pytest.raises(ValueError):
            soft.offset(h, {"tissue":bad})

def test_nasal_side_counter_motion_survives_lower_cheek_consensus(h):
    # The lower lateral points agree. At the inner edge both images contain
    # a contrary observation. A uniform brush used to worsen it by 1 mm.
    d = shape(h,"buccal",y=-.165)
    def lift_inner(rows, views):
        for r in rows:
            for i in (36,266):
                r["xy"][i][1]-=7.
    out, data = solve(h,d,change=lift_inner)
    anchor=h.anchors(out)
    assert "buccal" in data["parts"]
    assert np.max(abs(anchor[np.isin(h.ids,[36,266])])) < .005
    assert np.min(anchor[np.isin(h.ids,[187,411,205,425]),1]) < -.045
    assert data["regions"]["buccal"]["protected_pairs"] == [[36,266]]


def test_larger_consistent_signal_keeps_its_rank_below_the_cap(h):
    low,_ = solve(h,shape(h,"buccal",y=-.22))
    high,_ = solve(h,shape(h,"buccal",y=-.29))
    assert abs(high).max() > abs(low).max()*1.01
    assert np.max(abs(high)) <= .145


def test_unknown_cannot_supply_depth_span_or_outvote_a_session(h):
    d=shape(h,"malar",z=.14)
    out,data=solve(h,d,(35,35,-18),groups=["a","b","unknown"])
    assert not np.any(out[:,2])
    assert data["regions"]["malar"]["views"]==2
    a=shape(h,"malar",y=.12)
    def flip(rows,views):
        other,_,_=fixture(h,h.anchors(-a),(0,6,8))
        rows[1]["xy"]=other[1]["xy"]
    out,data=solve(h,a,(0,6,8),groups=["a","b","unknown"],change=flip)
    assert "malar" not in data["parts"]


def test_indirect_under_eye_cannot_survive_failed_parent(h,monkeypatch):
    d=shape(h,"malar",y=.11)
    def deny_malar(head,beta,views,field):
        return abs(field[1543,1])<.001
    monkeypatch.setattr(soft,"_accept",deny_malar)
    _,data=solve(h,d)
    assert "malar" not in data["parts"] and "orbital" not in data["parts"]


def test_actual_final_projection_records_scaled_pair(h,monkeypatch):
    d=shape(h,"malar",x=.14,y=-.055)
    orig=soft._accept
    def limit(head,beta,views,field):
        return np.max(np.linalg.norm(field,axis=1))<=.080 and orig(head,beta,views,field)
    monkeypatch.setattr(soft,"_accept",limit)
    out,data=solve(h,d)
    region=data["regions"]["malar"]
    assert region["factor"]==data["regions"]["orbital"]["factor"]<1.
    assert region["score"]["scope"]=="final_neutral"
    assert region["score"]["mean_mm"][1]<region["score"]["mean_mm"][0]
    assert np.linalg.norm(out,axis=1).max()<=.08



