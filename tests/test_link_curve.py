"""Inner lip midline and opening are disjoint evidence channels."""
import numpy as np
import pytest

from portrait_fit import link_curve as curve, motion, lip_seam
from portrait_fit.detail_guard import _LIPS
from test_lip_seam import scene


def _fit(rise=.065,opening=.0,yaw=0.,bad=None):
    h,b,v,row = scene(yaw,opening)
    base = h.deform(b,v["expression"])
    camera = tuple(np.asarray(v[k]) for k in ("K","R","t"))
    for ids in (lip_seam.UPPER,lip_seam.LOWER):
        for i,k in enumerate(ids[1:-1]):
            row["xy"][k][1] -= rise*28.*(1.-((i-4)/4.8)**4)
    if bad=="missing": row["weights"][82]=0.
    if bad=="blocked": v["large_residual_ids"]=[78]
    if bad=="side":
        for ids in (lip_seam.UPPER,lip_seam.LOWER):
            for k in ids[6:-1]:row["xy"][k][1]+=rise*55.
    active = motion._measure(h,base,v,row,camera)[2]
    return curve.solve(h,base,camera,active,v,row)


@pytest.mark.parametrize("rise",[.062,-.062])
def test_shared_curve_shift_preserves_lip_gap(rise):
    field,meta = _fit(rise)
    assert meta["applied"] and meta["control_after_px"]<meta["control_before_px"]
    a,b = [field[r[len(r)//2],1] for r in _LIPS]
    assert np.sign(a)==np.sign(b)==np.sign(rise) and min(abs(a),abs(b))>.022
    assert abs(a-b)<.028


@pytest.mark.parametrize("bad",["missing","blocked","side"])
def test_unsupported_rim_does_not_create_an_arc(bad):
    assert _fit(bad=bad) is None


def test_no_spurious_emotion_for_exact_curve():
    assert _fit(0.,0.) is None
