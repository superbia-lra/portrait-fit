"""An underfit but visible mouth is different from a single bad landmark."""
from copy import deepcopy

import numpy as np
import pytest

from test_lip_seam import scene
from portrait_fit import link_aperture as mouth,link_solver as solver,lip_seam as lip,link_guard
from portrait_fit.camera import project
from portrait_fit.detail_guard import _LIDS


def sample(amplitude=.16,yaw=0.,flags=(13,14)):
    h,b,v,row=scene(yaw,0.)
    base=h.deform(b,v['expression'])
    cam=tuple(np.asarray(v[k]) for k in ['K','R','t'])
    v['large_residual_ids']=list(flags)
    pts=h.anchors(base)
    rel={k:p for k,p in zip(h.ids,project(pts,*cam))}
    corners=np.array([rel[k] for k in (78,308)])
    across=corners[1]-corners[0]
    normal=across[::-1]*[-1.,1.]
    for ids,sign in zip((lip.UPPER,lip.LOWER),(-1.,1.)):
        for j,k in enumerate(ids[1:-1],1):
            row['xy'][k]=(np.asarray(row['xy'][k])+sign*amplitude*.5*(1.-((j-5.)/5.)**4)*normal).tolist()
    for k in (0,17,37,267,84,314):
        row['xy'][k]=(np.asarray(row['xy'][k])+(-1. if k in (0,37,267) else 1.)*amplitude*.2*normal).tolist()
    obs,_=solver.prepare(h,b,v,row)
    return h,b,v,obs,row


@pytest.mark.parametrize("yaw",[-10.,0.,10.])
def test_consistent_opening_can_be_recovered_without_moving_corners_or_eyes(yaw):
    h,b,v,obs,row = sample(.15,yaw,flags=(13,14,61,78))
    original = deepcopy((row,v))
    field,info = mouth.solve(h,b,v,obs,{})
    assert (row,v)==original
    assert info["mode"]=="visible_arc" and info["peak_mm"]<=1.91001
    assert info["control_after_px"]<info["control_before_px"]
    assert info["gap_after_px"]<info["gap_before_px"]
    assert link_guard.safe(h,b,v,{"mouth":field})
    assert not field[np.array(_LIDS[0][0])].any()
    assert np.linalg.norm(h.anchors(field)[np.isin(h.ids,[61,291])],axis=1).max()<.013
    assert h.anchors(field)[h.ids==13,1].item()>h.anchors(field)[h.ids==14,1].item()


@pytest.mark.parametrize("bad",["occluded","jaw","yaw","bad_center","no_signal","sparse","crossed",
                                "lost_end","bad_chord","inf","edited","outlier","unstable","unsafe"])
def test_bad_arc_cannot_resurrect_a_rejected_pose(bad,monkeypatch):
    h,b,v,obs,row = sample(0. if bad=="no_signal" else .15,30. if bad=="yaw" else 0.)
    assert obs is not None
    if bad=="occluded":row["weights"][80]=0.
    if bad=="jaw":obs.active[h.ids==17]=False
    if bad=="bad_center":row["xy"][14][1]+=40.
    if bad=="sparse":row["source"]="manual_sparse"
    if bad=="crossed":row["xy"][87]=row["xy"][82]
    if bad=="lost_end":v["used_ids"]=[k for k in v["used_ids"] if k!=78]
    if bad=="bad_chord":row["xy"][78]=row["xy"][308]
    if bad=="inf":row["xy"][191][0]=np.inf
    if bad=="edited":row["option"]={"corrections":{"13":[123,456]}}
    if bad=="outlier":row["xy"][191][0]-=30.
    if bad=="unstable":obs.active[h.roles=="lip"]=False
    if bad=="unsafe":monkeypatch.setattr(link_guard,"safe",lambda *args: False)
    assert mouth.solve(h,b,v,obs,{}) is None


def test_must_improve_both_direct_and_interleaved_samples():
    h,b,v,obs,row = sample(.15)
    obs.target[:] = obs.pred
    assert mouth.solve(h,b,v,obs,{}) is None


def test_intervening_strip_fades_without_forced_counter_motion():
    h,b,v,obs,row=sample(.12)
    a,c=np.asarray(row["xy"])[[61,291]]
    for j,k in enumerate((185,409)):
        row["xy"][k]=((1.-[.07,.93][j])*a+[.07,.93][j]*c).tolist()
        row["weights"][k]=1.
    d=obs.directions["upperLip"]
    restricted=mouth.restrict_roll(h,obs.base,obs.camera,v,row,d,1.)
    assert np.all(restricted*d>=0.) and np.linalg.norm(restricted)<np.linalg.norm(d)
    assert np.allclose(restricted[abs(obs.base[:,0])<.45],d[abs(obs.base[:,0])<.45])
    rejected=dict(v,large_residual_ids=[61,78,291,308])
    assert mouth.restrict_roll(h,obs.base,obs.camera,rejected,row,d,1.) is d
    row["weights"][185]=0.
    assert mouth.restrict_roll(h,obs.base,obs.camera,v,row,d,1.) is d


@pytest.mark.parametrize("missing",[(37,84,61,78),(267,314,291,308),(61,78,291,308),(78,308)])
def test_two_sides_and_one_intact_commissure_required(missing):
    from portrait_fit import link_score
    h,b,v,obs,row=sample(.15,flags=(13,14,*missing))
    obs,_=solver.prepare(h,b,v,link_score.masked(row))
    assert obs is not None
    assert mouth.solve(h,b,v,obs,{}) is None


def test_opening_must_not_overshoot_centre_even_when_flanks_want_more():
    from portrait_fit import link_score
    h,b,v,obs,row=sample(.15)
    row=link_score.masked(row)
    xy=np.asarray(row["xy"])
    pair=xy[[78,308]]
    chord=pair[1]-pair[0]
    normal=chord[::-1]*[-1.,1.]
    uv,w=lip._relative(xy[mouth._INNER],pair)
    uv=uv[:,1:-1]
    base=lip._profile(h,obs.base,obs.camera,uv)
    target=np.array([.0732,.1092,.12,.084,.048,.084,.12,.1092,.0732])
    for i,sign in enumerate((-.5,.5)):
        for j,k in enumerate(mouth._INNER[i,1:-1]):
            row["xy"][k]=(pair[0]+uv[i,j,0]*chord+(base[i,j]+sign*target[j])*normal).tolist()
    obs,_=solver.prepare(h,b,v,row)
    assert obs is not None
    proposal=mouth.solve(h,b,v,obs,{})
    assert proposal is not None
    d,info=proposal
    final=lip._profile(h,obs.base+d,obs.camera,uv)
    left=(target-(final[1]-base[1])+(final[0]-base[0]))*w
    assert np.min(left[2:7])>=-max(.25,.003*w)
    assert abs(left[4])<target[4]*w
    assert info["signed_gap_after_px"]==pytest.approx(left[4])


@pytest.mark.parametrize("i,k",[(0,37),(0,267),(1,84),(1,314)])
def test_outer_flank_cannot_enter_the_visible_slit(i,k):
    h,b,v,obs,row=sample(.15)
    xy=np.asarray(row["xy"])
    pair=xy[[78,308]]
    across=pair[1]-pair[0]
    normal=across[::-1]*[-1.,1.]
    uv,_=lip._relative(xy[mouth._INNER[i]],pair)
    x=lip._relative(xy[[k]],pair)[0][0,0]
    y=np.interp(x,uv[:,0],uv[:,1])
    row["xy"][k]=(pair[0]+x*across+(y+(.035 if not i else -.035))*normal).tolist()
    obs,_=solver.prepare(h,b,v,row)
    assert mouth.solve(h,b,v,obs,{}) is None
