"""Represent the same projected expression as the viewer, without exposing pixels."""
from copy import deepcopy
import json

import numpy as np
import pytest

from portrait_fit import link_readout as readout
from portrait_fit.camera import project
from portrait_fit.link_score import IDS
from test_review import demo, H


def sample(folder):
    view, row = demo(folder)
    view["used_ids"] = [int(i) for i in H.ids if i not in IDS]
    return view, row


def inspect(v, row, d=None):
    return readout.compare(H, np.zeros(len(H.dV)), v, row,
                           np.zeros_like(H.V) if d is None else d)


def test_relative_coordinates_are_local_under_in_plane_roll_and_scale():
    p = np.array([[60., 20.], [160., 20.], [110., 21.], [110., 29.]])
    expected = [.08, .05]
    for angle in [0., .35, -.4]:
        a,b = np.cos(angle), np.sin(angle)
        moved = p @ [[a,b],[-b,a]]*1.4+[12.,10.]
        w,gap,arc = readout._fraction(moved)
        assert w == pytest.approx(140.)
        assert [gap,arc] == pytest.approx(expected)


def test_diagnostics_are_read_only_and_avoid_heldout_probes(tmp_path):
    v,r = sample(tmp_path)
    prior = deepcopy((v,r))
    s = inspect(v,r)
    assert set(s) == {"mouth","left","right"}
    for k in s:
        m = s[k]
        assert m["state"]=="ok"
        assert m["gap"][0] == pytest.approx(m["gap"][1])
        assert m["gap"][1] == m["gap"][2]
        assert m["warnings"] == []
    assert s["mouth"]["width"] == pytest.approx([100.]*3)
    assert (v,r)==prior
    for k in IDS:
        r["xy"][k] = [12345.,-34.]
        r["weights"][k] = 0.
    assert inspect(v,r)==s
    assert not any(bad in json.dumps(s,allow_nan=False) for bad in ("xy","index","path","pose","day A","test"))


def test_verify_false_gap_applied_and_no_lip_shape_mixing(tmp_path):
    v,r = sample(tmp_path)
    r["xy"][13][1]-=6
    r["xy"][14][1]+=6
    v["large_residual_ids"]=[13]
    x=inspect(v,r)
    assert x["mouth"]["warnings"] == ["flagged","too_closed"]
    ym = np.mean([r["xy"][i][1] for i in (13,14)])
    r["xy"][13][1]=r["xy"][14][1]=ym
    v["large_residual_ids"]=[]
    from portrait_fit.link_aperture import _strips
    change=.12*_strips(H,H.V).sum(0)
    y=inspect(v,r,change)
    assert "too_open" in y["mouth"]["warnings"]
    assert y["mouth"]["gap"][2]>y["mouth"]["gap"][1]
    assert y["left"]==x["left"] and y["right"]==x["right"]


@pytest.mark.parametrize("key",["missing","occluded","outside","bounds","manual","nan","weak","tilt"])
def test_do_not_supply_numbers_on_unsupported_regions(tmp_path,key):
    v,r = sample(tmp_path)
    if key=="missing":v["used_ids"].remove(308)
    if key=="occluded":r["weights"][14]=0.
    if key=="outside":r["xy"][13][1]=10001.
    if key=="bounds":r["xy"][14][1]-=20.
    if key=="manual":r["option"]={"corrections":{"13":[2,3]}}
    if key=="nan":r["xy"][78][0]=float("nan")
    if key=="weak":r["xy"][308][0]=r["xy"][78][0]+17
    if key=="tilt":v["t"]=[56.,0.,62.]
    s=inspect(v,r)
    assert s["mouth"]["state"]!="ok" and "gap" not in s["mouth"]
    if key in ("missing","occluded","outside","bounds","nan","weak"):
        assert s["left"]["state"]==s["right"]["state"]=="ok"
    json.dumps(s,allow_nan=False)


def test_medians_and_signed_bend(tmp_path):
    v,r=sample(tmp_path)
    for k in (13,14):r["xy"][k][1]+=6.
    for k in (160,159,158):r["xy"][k][1]-=5.
    s=inspect(v,r)
    assert "flat" in s["mouth"]["warnings"]
    assert "too_closed" in s["left"]["warnings"]
    assert s["right"]["warnings"]==[]
    r["weights"][144]=0.
    assert inspect(v,r)["left"]=={"state":"missing"}

def test_eye_samples_cannot_collapse_or_reverse(tmp_path):
    v,r=sample(tmp_path)
    for k in (160,159,158):
        r['xy'][k]=list(r['xy'][145])
    assert inspect(v,r)["left"] == {"state":"missing"}
    assert inspect(v,r)["right"]["state"] == "ok"


def test_both_surfaces_must_be_visible(tmp_path,monkeypatch):
    v,r=sample(tmp_path)
    from portrait_fit import surface
    seen=[]
    def mask(h,verts,*camera):
        seen.append(verts.copy())
        return (h.ids != (78 if len(seen)==2 else 263))
    monkeypatch.setattr(surface,"visible",mask)
    change=np.zeros_like(H.V)
    change[235,1]=.015
    stats=inspect(v,r,change)
    assert stats["mouth"] == stats["right"] == {"state":"missing"}
    assert stats["left"]["state"] == "ok"
    assert len(seen)==2
    np.testing.assert_allclose(seen[1]-seen[0],change,atol=1.e-12)


def test_roll_uses_displayed_eye_side(tmp_path):
    v,r=sample(tmp_path)
    v["R"]=(np.diag([-1.,-1.,1.])@v["R"]).tolist()
    xy=np.zeros((478,2))
    xy[H.ids]=project(H.L,v["K"],v["R"],v["t"])
    xy[[160,159,158],1]+=5.
    r["xy"]=xy.tolist()
    assert xy[33,0] > xy[263,0]
    s=inspect(v,r)
    assert s["right"]["warnings"] == ["too_closed"]
    assert s["left"]["warnings"]==[]
