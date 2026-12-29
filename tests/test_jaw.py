"""A jaw measurement is made on the current silhouette, never a fixed landmark."""
from dataclasses import replace

import numpy as np

from portrait_fit import detail, jaw
from portrait_fit.camera import project
from portrait_fit.head import load_head
from portrait_fit.surface import contour_contacts
from test_detail import fixture


H=load_head()


def jaws(shifts,yaws=(0,6,-4)):
    rows,b,views=fixture(H,np.zeros_like(H.L),yaws)
    keys=np.isin(H.ids,[132,361,58,288,172,397,136,365,150,379])
    for r,q,change in zip(rows,views,shifts):
        k,R,t=(np.array(q[key]) for key in ("K","R","t"))
        v=H.deform(b)
        xy=np.array(r["xy"])
        a,c,w,valid=contour_contacts(H,v,k,R,t,xy[H.ids])
        good=keys & valid
        pts=v[a]*(1-w[:,None])+v[c]*w[:,None]
        pts[:,0]+=change*np.sign(pts[:,0])
        xy[H.ids[good]]=project(pts,k,R,t)[good]
        r["xy"]=xy.tolist()
        for i in H.ids[good]:
            r["weights"][i]=1.
            q["used_ids"].append(int(i))
    return rows,b,views


def test_gently_widen_the_supporting_arc_without_moving_mouth_eyes_or_chin_tip():
    rows,b,views=jaws([.19,.21,.18])
    data=detail.compute(H,rows,b,views)
    assert "jaw" in data["applied"]
    d=detail.offset(H,{"detail":data})
    y=H.V[:,1]
    assert np.max(abs(d[:,0]))>.045
    assert np.max(abs(d[:,0]))<=.1651
    assert not d[(y>-2.) | (abs(H.V[:,0])<2.2)].any()
    assert not d[:,1:].any()
    summary=data["regions"]["jaw"]
    assert summary["views"]==3 and not summary["asymmetry"] and not summary["depth"]
    assert summary["score"]["mean_mm"][1]<summary["score"]["mean_mm"][0]


def test_never_narrow_the_jaw_based_on_a_single_bad_frame_or_oblique_contacts():
    for args in [([-.6,.0,.0],),([-.35,-.2,-.2],(32,36,-37)),([.3,-.3,.0],),
                 ([0.,0.,0.],)]:
        rows,b,views=jaws(*args)
        data=detail.compute(H,rows,b,views)
        assert "jaw" not in data["applied"]


def test_occluded_side_cannot_be_filled_from_the_other_half():
    rows,b,views=jaws([.18,.21,.2])
    for r in rows:
        for i in H.ids[(H.roles=="outline") & (H.L[:,0]>0)]:
            r["weights"][i]=0.
    assert "jaw" not in detail.compute(H,rows,b,views)["applied"]
