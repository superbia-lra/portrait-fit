"""An over-open base pose can mimic a smile. Test neutral and talking lips separately."""
from copy import deepcopy

import numpy as np
import pytest

from test_lip_seam import scene
from portrait_fit import link_aperture as arc,link_guard,link_solver,lip_seam,link_score
from portrait_fit.detail_guard import _LIPS, _LIDS


def closed(yaw=0.,opening=.005,scale=1.):
    h,b,v,r=scene(yaw,0.)
    xy=np.array(r["xy"])
    for j,(up,down) in enumerate(zip(lip_seam.UPPER[1:-1],lip_seam.LOWER[1:-1],strict=True)):
        chord=xy[308]-xy[78]
        middle=(xy[up]+xy[down])*.5
        sep=opening*chord[::-1]*[-1.,1.]*(1.-((j-4)/5.)**4)
        xy[up],xy[down]=middle-sep*.5,middle+sep*.5
    r["xy"]=(xy*scale).tolist()
    r["width"],r["height"]=round(r["width"]*scale),round(r["height"]*scale)
    K=np.array(v["K"])
    K[:2]*=scale
    v["K"]=K.tolist()
    obs,_=link_solver.prepare(h,b,v,r)
    assert obs is not None
    return h,b,v,obs


@pytest.mark.parametrize("yaw,scale",[(-10.,1.),(0.,1.),(10.,1.),(0.,.72),(0.,1.5)])
def test_excess_opening_contracts_without_changing_neutral_or_eyes(yaw,scale):
    h,b,v,obs=closed(yaw,scale=scale)
    prior=deepcopy((v,obs.row))
    d,info=arc.contact(h,b,v,obs,{})
    assert prior==(v,obs.row)
    assert info["mode"]=="lip_contact" and info["aperture"] and info["applied"]
    assert info["control_after_px"]<info["control_before_px"]
    assert info["gap_after_px"]<info["gap_before_px"]*.80
    assert .0<info["peak_mm"]<=2.
    assert link_guard.safe(h,b,v,{"mouth":d})
    assert np.count_nonzero(d[np.asarray(_LIDS[0][1])])==0
    assert np.max(abs(h.anchors(d)[np.isin(h.ids,(61,78,291,308))]))<1.e-5
    assert d[_LIPS[0][8],1]<0.<d[_LIPS[1][4],1]
    assert arc._ordered(obs.base,obs.base+d)


@pytest.mark.parametrize("bad",["talk","parted","side","flare","distorted","cross","pose","mask","corner","flag",
                                "edit","missing","bound","nan","lateral","unreliable","inactive","unsafe","no_gain"])
def test_no_false_seal_when_evidence_disagrees(bad,monkeypatch):
    h,b,v,o=closed(25. if bad=="pose" else 0.,.11 if bad=="talk" else .035 if bad=="parted" else .005)
    r=o.row
    if bad=="side":
        for k in lip_seam.LOWER[6:-1]:r["xy"][k][1]+=5.
    if bad=="flare":r["xy"][88][1]+=6.
    if bad=="distorted":r["xy"][312]=r["xy"][82]
    if bad=="cross":r["xy"][37]=r["xy"][84]
    if bad=="mask":r["weights"][81]=0.
    if bad=="corner":v["used_ids"].remove(78)
    if bad=="flag":v["large_residual_ids"]=[61]
    if bad=="edit":r["option"]={"corrections":{"14":[0,0]}}
    if bad=="missing":r.pop("xy")
    if bad=="bound":r["xy"][17][1]=r["height"]+.5
    if bad=="nan":r["weights"][37]=float("nan")
    if bad=="lateral":r["xy"][61][0]+=80.
    if bad=="unreliable":r["source"]="manual_sparse"
    if bad=="inactive":o.active[h.ids==13]=False
    if bad=="unsafe":monkeypatch.setattr(link_guard,"safe",lambda *a: False)
    if bad=="no_gain":o.target[:]=o.pred
    assert arc.contact(h,b,v,o,{}) is None


def test_existing_outer_lip_and_live_view_must_be_preserved():
    h,b,v,o=closed()
    d,_=arc.contact(h,b,v,o,{})
    bad=o.base.copy()
    bad[_LIPS[0][7],1]=bad[_LIPS[1][4],1]-1.
    assert not arc._ordered(o.base,bad)
    trial=o.base.copy()
    trial[_LIPS[1][3],0]=trial[_LIPS[1][4],0]
    assert not arc._ordered(o.base,trial)
    assert arc.contact(h,b,v,o,{"mouth":d}) is None


def test_all_registered_layers_and_heldout_measurements_are_independent():
    h,b,v,o=closed()
    r=link_score.masked(o.row)
    before=deepcopy(r)
    a,_=link_solver.prepare(h,b,v,r)
    d,info=arc.contact(h,b,v,a,{})
    assert info["mode"]=="lip_contact"
    parts,note=link_solver.finish(h,b,v,a,{})
    assert note["regions"]["mouth"]["curve"]["mode"]=="lip_contact"
    assert link_guard.safe(h,b,v,parts)
    assert before==r
    assert d.shape==h.V.shape
