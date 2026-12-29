"""Relative contrast cues cannot enter either neutral or evaluated geometry."""
import numpy as np
import cv2
from portrait_fit import accents
from portrait_fit.head import load_head
from portrait_fit.raster import render
from test_detail import fixture

H=load_head()


def sample():
    rows,b,views=fixture(H,np.zeros_like(H.L),(0,4,-3))
    return rows,b,views


def pattern(row,magnitude):
    # Synthetic analytic bands, with no photographic fixture or reference texture.
    f=np.full((1000,1000,3),185,np.uint8)
    xy=np.round(row["xy"]).astype(np.int32)
    for chain in ((33,161,160,159,158,157,133),(263,388,387,386,385,384,362)):
        cv2.polylines(f,[xy[list(chain)]],False,[int(180-magnitude)]*3,5)
    cv2.fillPoly(f,[xy[[61,40,37,0,267,270,291,314,17,84]]],[int(185-magnitude*.5)]*3)
    return f


def test_measure_requires_repeated_local_evidence_no_original_bytes():
    rows,_,views=sample()
    def image(row):
        return pattern(row,100)
    assert accents.measure(rows,views[:1],loader=image) is None
    assert accents.measure(rows,views,loader=lambda r:None) is None
    res=accents.measure(rows,views,loader=image)
    assert res["upper"]>.23 and res["lips"]>.09 and res["upper"]>res["lower"]
    assert set(res)=={"upper","lower","lips","samples"} and res["samples"]==3
    assert all(type(v) in (float,int) for v in res.values())
    blank=accents.measure(rows,views,loader=lambda r:np.full((1000,1000,3),180,dtype=np.uint8))
    assert blank is None
    for row in rows:
        row["weights"]=[0]*478
    assert accents.measure(rows,views,loader=image) is None


def test_excluded_side_does_not_justify_edge_tone_and_one_group_cannot_dominate():
    rows,_,views=sample()
    rows[0]["group"]=rows[1]["group"]="a"
    result=accents.measure(rows,views,loader=lambda r:pattern(r,115 if r["group"]=='a' else 65))
    assert result["upper"]<=.65 and result["lips"]<.33
    for i,r in enumerate(rows):
        if i!=2:
            for k in (33,263):
                r["weights"][k]=0
    only_lip=accents.measure(rows,views,loader=lambda r:pattern(r,115))
    assert only_lip["upper"]==0. and only_lip["lips"]>0.


def test_dynamic_geometry_and_alpha_are_untouched_by_tone():
    rows,b,views=sample()
    settings=accents.measure(rows,views,loader=lambda r:pattern(r,110))
    weights=accents.mask(H,settings)
    assert weights.shape==(len(H.V),) and weights.min()>=.2 and weights.max()<=1.
    assert weights[0]<weights[44] and weights[468]<1 and weights[132]==1
    assert np.all(weights[H.V[:,1]>3]==1.)
    def read(**kw):
        z=render(H,b,views[0],(100.,60.,800.),384,**kw)
        return cv2.imdecode(np.frombuffer(z,np.uint8),cv2.IMREAD_UNCHANGED)
    a=read()
    b1=read(tone=weights)
    assert np.max(abs(a[:,:,:3].astype(int)-b1[:,:,:3]))>12
    np.testing.assert_array_equal(a[:,:,3],b1[:,:,3])
    np.testing.assert_array_equal(a,read())


def test_follow_brow_lift_and_avoid_eye_socket():
    from portrait_fit.appearance import brows
    rows,b,views=sample()
    guide=brows(H,b,views,rows)
    v=views[0]
    moved=accents.follow(H,b,dict(v,expression=[0.,0.,0.,.5,0.]),guide)
    assert moved["V"].shape==guide["V"].shape
    np.testing.assert_array_equal(guide["F"],moved["F"])
    assert np.median(moved["V"][:,1]-guide["V"][:,1])>.06
    assert np.min(moved["V"][:,2])>3.4
