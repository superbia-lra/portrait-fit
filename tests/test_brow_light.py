"""A handful of pooled light-profile values can steer the detachable brow only."""
import numpy as np
import pytest
import cv2
from portrait_fit import accents,appearance
from portrait_fit.head import load_head
from portrait_fit.raster import render
from test_detail import fixture

H=load_head()


def paint(row,shift=.035,dark=84,thickness=12,one=False):
    src=np.full((1000,1000,3),188,dtype=np.uint8)
    xy=np.asarray(row["xy"])
    for side in appearance._SIDES[:1 if one else 2]:
        c=.5*(xy[side[:5]]+xy[side[5:]])
        line=c+[0.,np.linalg.norm(c[0]-c[-1])*shift]
        cv2.polylines(src,[np.rint(line).astype(np.int32)],False,(dark,)*3,thickness)
    return src


def data():
    return fixture(H,np.zeros_like(H.L),(0,1,-1))


def test_repeated_luminance_summaries_shift_and_shade_the_guide_only():
    rows,b,views=data()
    initial=appearance.brows(H,b,views,rows)
    _,profile=accents.study(rows,views,loader=paint)
    assert set(profile)=={"shift","width","contrast","views"}
    assert profile["views"]==3 and np.median(profile["shift"])>.014
    assert all(len(profile[k])==5 for k in ("shift","width","contrast"))
    guide=appearance.brows(H,b,views,rows,profile=profile)
    assert .034<np.median(initial["V"][:,1]-guide["V"][:,1])<.23
    assert guide["shade"].shape==(len(guide["V"]),)
    shade=guide["shade"].reshape(2,-1,5)
    assert .21<=shade.min()<.65 and shade.max()<=.98
    assert shade[1,25,2]<shade[1,25,0] and shade[1,25,2]<shade[1,0,2]
    assert np.isfinite(guide["V"]).all()
    np.testing.assert_array_equal(guide["F"],initial["F"])
    kwargs=(H,b,views[0],(100.,60.,800.),352)
    assert render(*kwargs,brows=guide)!=render(*kwargs,brows={k:v for k,v in guide.items() if k!="shade"})
    np.testing.assert_array_equal(initial["V"],appearance.brows(H,b,views,rows)["V"])


def test_no_brow_profile_from_uniform_shadow_or_a_single_image():
    rows,b,views=data()
    assert accents.study(rows,views[:1],loader=paint)[1] is None
    assert accents.study(rows,views,loader=lambda r:paint(r,dark=186))[1] is None
    assert accents.study(rows,views,loader=lambda r:paint(r,one=True))[1] is None
    assert accents.study(rows,views,loader=lambda r:np.repeat(
        np.repeat(np.linspace(82,241,1000,dtype=np.uint8)[:,None,None],3,2),1000,1))[1] is None
    for r in rows:
        r["pixel_hash"]="same"
    assert accents.study(rows,views,loader=paint)[1] is None


def test_protect_hidden_brow_and_reject_invalid_saved_profiles():
    rows,b,views=data()
    for row in rows:
        for i in appearance._SIDES[0]:
            row["weights"][i]=0
    assert accents.study(rows,views,loader=paint)[1] is None
    rows,b,views=data()
    _,profile=accents.study(rows,views,loader=paint)
    for bad in [dict(profile,shift=[2.]*5),dict(profile,width=[float("nan")]*5),dict(profile,contrast=[.2])]:
        with pytest.raises(ValueError,match="眉"):
            appearance.brows(H,b,views,rows,profile=bad)

