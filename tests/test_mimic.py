"""Per-view shape is optional. Never let a transient gap enter the neutral face."""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pytest

from portrait_fit import mimic, scene
from portrait_fit.head import load_head
from portrait_fit.detail_guard import issues
from test_detail import fixture


@pytest.fixture(scope='module')
def h():
    return load_head()


def input_face(h, *, mouth=0., eyes=0., yaw=0):
    t=np.zeros_like(h.L)
    t[h.ids==13,1]=mouth*.52
    t[h.ids==14,1]=-mouth*.48
    t[np.isin(h.ids,[159,386,158,385,160,387]),1]=eyes*.65
    t[np.isin(h.ids,[145,374,153,380,144,373]),1]=-eyes*.35
    rows,b,views=fixture(h,t,(yaw,))
    return b,views[0],rows[0]


def measure(h,d,first,second):
    a=h.anchors(d)
    return float((a[h.ids==first,1]-a[h.ids==second,1]).item())


def test_talking_image_can_part_lips_without_lowering_chin(h):
    b,v,r=input_face(h,mouth=.55)
    snap=deepcopy((v,r))
    pose=mimic.estimate(h,b,v,r)
    assert (v,r)==snap and pose is not None
    assert "lips" in pose["areas"] and "eyes" not in pose["areas"]
    d=mimic.offset(h,dict(v,pose=json.loads(json.dumps(pose,allow_nan=False))))
    assert .24 < measure(h,d,13,14) < .61
    assert np.max(abs(h.anchors(d)[np.isin(h.roles,["chin","lid","corner"])])) < .007
    assert not issues(h,b,d,[v["expression"]])
    assert not mimic.offset(h,v).any()


@pytest.mark.parametrize("amount",[-.22,.16])
def test_opening_eyes_does_not_sculpt_lips_or_identity(h,amount):
    b,v,r=input_face(h,eyes=amount)
    before=h.V.copy()
    pose=mimic.estimate(h,b,v,r)
    assert pose and "eyes" in pose["areas"]
    d=mimic.offset(h,dict(v,pose=pose))
    assert .24 < measure(h,d,159,145)/amount < 1.05
    assert np.max(abs(h.anchors(d)[np.isin(h.roles,["lip","chin"])])) < 1.e-6
    np.testing.assert_array_equal(h.V,before)
    assert not issues(h,b,d,[v["expression"]])


def test_ignore_single_bad_pixel_and_unsuitable_photos(h):
    for change in ("neutral","masked","sparse","yaw","outlier","tiny","fallen_eye"):
        b,v,r=input_face(h,mouth=.5 if change not in ("neutral","fallen_eye") else 0.,yaw=68 if change=="yaw" else 1)
        if change=="masked":r["weights"][14]=0
        if change=="sparse":r["source"]="manual_sparse"
        if change=="outlier":r["xy"][13][1]-=260
        if change=="tiny":r["xy"][61]=r["xy"][291]
        if change=="fallen_eye":r["xy"][159][1]+=10.
        assert mimic.estimate(h,b,v,r) is None,change


def test_pose_in_view_archive_never_contaminates_neutral(tmp_path,h):
    b,v,r=input_face(h,mouth=.55)
    v["pose"]=mimic.estimate(h,b,v,r)
    _,meta=scene._archive(tmp_path,h,b,[v],[r],"pose",96,likeness=True)
    np.testing.assert_allclose(mimic.offset(h,meta["views"][0]),mimic.offset(h,v))
    with np.load(tmp_path/"geometry.npz",allow_pickle=False) as data:
        np.testing.assert_allclose(data["neutral"],h.V)
    for bad in (dict(indices=[-2],offsets=[[0,0,.15]]),
                dict(indices=[33],offsets=[[0,0,4]]),dict(indices=[33],offsets=[[0,0,float('nan')]])):
        with pytest.raises(ValueError):
            mimic.offset(h,{"pose":dict(v["pose"],**bad)})


def test_mouth_corners_can_smile_without_prying_the_lips_open(h):
    b,v,r=input_face(h)
    for k in (61,291,78,308):
        r["xy"][k][1]-=5.3
    pose=mimic.estimate(h,b,v,r)
    assert pose and "corners" in pose["areas"]
    d=mimic.offset(h,dict(v,pose=pose))
    assert .07 < measure(h,d,61,13) < .21
    assert abs(measure(h,d,13,14))<.012
    assert not issues(h,b,d,[v["expression"]])
    r["weights"][291]=0.
    assert mimic.estimate(h,b,v,r) is None


def test_asymmetric_error_on_one_lip_corner_cannot_flip_mood(h):
    b,v,r=input_face(h)
    r["xy"][61][1]-=7
    assert mimic.estimate(h,b,v,r) is None


