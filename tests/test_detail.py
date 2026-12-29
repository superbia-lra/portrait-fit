"""Recovery and counterexamples for the second pass. All fixtures are synthetic."""
import copy
import json

import numpy as np
import pytest
from scipy.spatial import cKDTree

from portrait_fit.head import load_head
from portrait_fit import detail


@pytest.fixture(scope="module")
def h():
    return load_head()


def fixture(h, target, yaws=(0, -40, 40), *, known=False, groups=None, expr=None):
    rows, views = [], []
    beta = np.zeros(len(h.dV))
    for i, yaw in enumerate(yaws):
        a = np.deg2rad(yaw)
        R = np.array([[np.cos(a), 0., -np.sin(a)], [0., -1., 0.], [-np.sin(a), 0., -np.cos(a)]])
        t = np.array([.7,-1.6,66.7+i])
        K = np.array([[1700.,0.,499.5],[0.,1700.,499.5],[0.,0.,1.]])
        e = np.zeros(len(h.dE)) if expr is None else np.array(expr)
        observed = h.anchors(h.deform(beta, e)) + target
        p = (observed @ R.T + t) @ K.T
        xy, w = np.zeros((478,2)), np.zeros(478)
        xy[h.ids] = p[:,:2] / p[:,2:]
        w[h.ids] = h.roles != "outline"
        rows.append(dict(width=1000,height=1000,xy=xy.tolist(),weights=w.tolist(),status="ok",
                         transform={"mirror":False if known else None},asymmetry_allowed=known,
                         group=groups[i] if groups else f"session-{i}",source="detector",
                         sha256=f"image-{i}",pixel_hash=f"pixels-{i}"))
        views.append(dict(index=i,K=K.tolist(),R=R.tolist(),t=t.tolist(),yaw=yaw,
                          expression=e.tolist(),used_ids=h.ids[w[h.ids]>0].tolist()))
    return rows, beta, views


def evaluate(h, target, *args, **kwargs):
    rows, beta, views = fixture(h, target, *args, **kwargs)
    snap = copy.deepcopy((rows,views))
    data = detail.compute(h, rows, beta, views)
    assert (rows,views) == snap
    restored = json.loads(json.dumps(data,allow_nan=False))
    delta = detail.offset(h, {"detail":restored})
    assert delta.shape == h.V.shape and np.isfinite(delta).all()
    return data, h.anchors(delta), delta


def test_no_data_or_one_photo_or_exact_solution_is_no_motion(h):
    target = (h.roles=="lid")[:,None] * np.array([.05,.09,0.])
    for t,angles in ((target, ()), (target,(10,)), (target*0,(0,-40,40))):
        data, _, d = evaluate(h,t,angles)
        assert not d.any() and data["applied"] == []
    assert not detail.offset(h, {}).any()


def test_eye_curve_recovers_the_peak_without_moving_the_back(h):
    target = np.zeros_like(h.L)
    target[np.isin(h.ids,[159,386,160,387]),1] = .11
    target[np.isin(h.ids,[157,384,158,385]),1] = -.04
    data, actual, d = evaluate(h,target)
    assert "eyes" in data["applied"]
    assert actual[h.ids==159,1].item() > .018
    assert np.linalg.norm(actual-target) < np.linalg.norm(target)
    assert not d[h.V[:,2] < 3].any()
    assert np.max(np.linalg.norm(d,axis=1)) <= .13
    assert not d[np.abs(h.V[:,1])>4.0].any()


def test_depth_requires_oblique_views_at_that_anchor(h):
    target = np.zeros_like(h.L)
    target[np.isin(h.ids,[1,4,94,2]),2] = .135
    data, actual, _ = evaluate(h,target,(0,3,-5))
    assert not data["regions"]["nose"]["depth"]
    assert np.max(np.abs(actual[:,2])) < .0001
    data, actual, _ = evaluate(h,target,(1,-41,40))
    assert data["regions"]["nose"]["depth"]
    assert actual[h.ids==1,2].item() > .025
    rows, beta, views = fixture(h,target,(0,5,42))
    for k in h.ids[h.roles=="nose"]:
        rows[-1]["weights"][k] = 0
    info = detail.compute(h,rows,beta,views)
    assert not info["regions"]["nose"]["depth"]


def test_lip_peak_and_sublabial_motion_have_different_support(h):
    target = np.zeros_like(h.L)
    target[np.isin(h.ids,[37,267,39,269]),1] = .09
    target[h.ids==0,1] = -.055
    target[h.ids==200,2] = -.14
    target[h.ids==199,2] = -.07
    data, a, _ = evaluate(h,target)
    assert {"lips","chin"}.issubset(data["applied"])
    assert (a[h.ids==37,1]-a[h.ids==0,1]).item() > .012
    assert a[h.ids==200,2].item() < -.018
    assert np.abs(a[h.ids==17,2]).item() < .012
    assert abs((a[h.ids==13,1]-a[h.ids==14,1]).item()) < .012


def test_known_single_side_requires_two_consistent_groups(h):
    target = np.zeros_like(h.L)
    target[np.isin(h.ids,[129,48,49,64]),0] = -.14
    mirror = cKDTree(h.V).query(h.V*[-1,1,1])[1]
    for known,groups in ((False,None),(True,["same"]*3),(True,["unknown"]*3)):
        info, _, d = evaluate(h,target,(0,-6,8),known=known,groups=groups)
        np.testing.assert_allclose(d, d[mirror]*[-1,1,1],atol=1e-7)
        assert not info["regions"]["nose"]["asymmetry"]
    info, a, _ = evaluate(h,target,(0,-6,8),known=True)
    assert info["regions"]["nose"]["asymmetry"]
    assert (abs(a[h.ids==129,0])-abs(a[h.ids==358,0])).item() > .01


def test_do_not_bake_expression_even_when_expression_estimate_is_wrong(h):
    for name in ("squint","smile","jaw_open","lip_purse"):
        data, a, d = evaluate(h, h.dEL[h.expression_names.index(name)]*.5)
        mask = h.roles=="lid" if name=="squint" else np.isin(h.roles,["lip","chin"])
        assert np.max(np.linalg.norm(a[mask],axis=1)) < .022, (name,data["applied"])


def test_duplicate_frame_and_isolated_outlier_cannot_drive_shape(h):
    target = np.zeros_like(h.L)
    rows, beta, views = fixture(h,target,(0,2,-5))
    for k in (129,48,64,49):
        rows[0]["xy"][k][0] += 12.
    for i in range(3,8):
        rows.append(copy.deepcopy(rows[0]))
        views.append(dict(views[0],index=i))
    data = detail.compute(h,rows,beta,views)
    assert "nose" not in data["applied"]


def test_reading_refuses_wrong_head_nonfinite_large_or_repeated_indices(h):
    target = np.zeros_like(h.L)
    target[np.isin(h.ids,[37,267,39,269]),1] = .12
    data, _, _ = evaluate(h,target)
    assert len(data["indices"]) > 2
    for changes in ({"topology":"bogus"},{"indices":[0,0],"offsets":[[.001,0,0]]*2},
                    {"indices":[0],"offsets":[[float("nan"),0,0]]},
                    {"indices":[-1],"offsets":[[0,0,0]]},{"indices":[0],"offsets":[[1.,0.,0.]]}):
        with pytest.raises(ValueError):
            detail.offset(h, {"detail":dict(data,**changes)})


def test_group_aliases_and_unknown_are_not_two_sessions(h):
    target = np.zeros_like(h.L)
    target[np.isin(h.ids,[129,48,49,64]),0] = -.14
    for groups in (["Day1","day1"," DAY1 "],["A","UNKNOWN"," unknown "]):
        info, _, _ = evaluate(h,target,(0,-6,8),known=True,groups=groups)
        assert not info["regions"]["nose"]["asymmetry"]


def test_odd_modes_cannot_smuggle_a_rejected_shape(h, monkeypatch):
    target = np.zeros_like(h.L)
    target[np.isin(h.ids,[129,48,49,64]),0] = -.14
    target[np.isin(h.ids,[358,278,279,294]),0] = .04
    monkeypatch.setattr(detail,"_replicates",lambda *args:(0,2))
    info, _, d = evaluate(h,target,(0,-6,8),known=True)
    assert "nose" not in info["applied"]
    assert not d.any()

def test_lid_samples_slide_along_the_same_curve_without_distorting_eye_shape(h):
    # Points sampled from an unchanged piecewise linear lid. They have moved
    # toward the next point but stay on the same arc, up to discretization.
    target = np.zeros_like(h.L)
    for chain in ((33,161,160,159,158,157,133),(263,388,387,386,385,384,362)):
        idx = [int(np.where(h.ids==k)[0][0]) for k in chain]
        target[idx[1:-1]] = .25*(h.L[idx[2:]]-h.L[idx[1:-1]])
    _, a, d = evaluate(h,target,(0,3,-3))
    assert np.max(np.abs(a[h.roles=="lid",0])) < .006
    assert np.max(np.linalg.norm(a[h.roles=="lid"],axis=1)) < .035


def test_camera_disagreement_cannot_become_a_deeper_nose(h):
    # Same mesh projected with an image-wide similarity bias in every frame.
    rows, beta, views = fixture(h,np.zeros_like(h.L),(2,-37,41))
    for row in rows:
        xy=np.array(row["xy"])
        row["xy"]=((xy-500.)*1.035+np.array([502.,497.])).tolist()
    data=detail.compute(h,rows,beta,views)
    d=detail.offset(h,{"detail":data})
    assert np.max(np.linalg.norm(d,axis=1)) < .025, data["applied"]


def test_bilateral_support_in_same_photo_for_asymmetry(h):
    target=np.zeros_like(h.L)
    target[np.isin(h.ids,[129,48,49,64]),0]=-.14
    rows,b,views=fixture(h,target,(0,2,-4),known=True)
    for row in rows[1:]:
        for k in (358,278,279,294):
            row["weights"][k]=0
    data=detail.compute(h,rows,b,views)
    assert not data["regions"]["nose"]["asymmetry"]


def test_candidate_losing_otherwise_visible_points_is_not_credited(h,monkeypatch):
    original=detail.visible
    def occlude_if_edited(head,vertices,*a):
        flags=original(head,vertices,*a)
        if np.max(abs(vertices-h.V))>.0002:
            flags[h.ids==37]=False
        return flags
    monkeypatch.setattr(detail,"visible",occlude_if_edited)
    target=np.zeros_like(h.L)
    target[np.isin(h.ids,[37,267,39,269]),1]=.13
    data,_,_=evaluate(h,target)
    assert "lips" not in data["applied"] and data["regions"]["lips"]["reason"]=="visibility"


