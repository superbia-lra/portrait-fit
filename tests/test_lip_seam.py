"""Interior mouth contours are measured as curves, never reindexed as mesh vertices."""
import numpy as np
import pytest

from portrait_fit import motion, tissue_guard, lip_seam
from portrait_fit.camera import project
from portrait_fit.detail_guard import _LIPS, _LIDS
from portrait_fit.head import load_head
from test_detail import fixture


def scene(yaw=0., amount=.105):
    h=load_head()
    rows,b,views=fixture(h,np.zeros_like(h.L),(yaw,),expr=[.22,.27,.0,0.,0.])
    row,v=rows[0],views[0]
    points=h.deform(b,v["expression"])
    cam=[v[k] for k in ("K","R","t")]
    corners=project(h.anchors(points)[np.isin(h.ids,[78,308])],*cam)
    a=corners[0]
    x=corners[1]-a
    frame=np.array([x,x[::-1]*[-1.,1.]])
    for ids,line,sign in zip((lip_seam.UPPER,lip_seam.LOWER),_LIPS,(1.,-1.)):
        q=points[line].copy()
        pos=q[:,0]/max(abs(q[:,0]))
        q[:,1]+=sign*amount*(1.-pos**6)*np.exp(-((abs(pos)-.61)/.34)**2)
        uv=(project(q,*cam)-a)@frame.T/(x@x)
        for k,t in zip(ids[1:-1],np.arange(1,10)*.10):
            row["xy"][k]=(a+np.array([t,np.interp(t,uv[:,0],uv[:,1])])@frame).tolist()
            row["weights"][k]=1.
    return h,b,v,row


@pytest.mark.parametrize("yaw",[-12.,0.,13.])
def test_open_shoulders_on_either_side_of_centre_without_changing_neutral(yaw):
    h,b,v,row=scene(yaw)
    layer=lip_seam.refine(h,b,v,row,None)
    assert layer is not None
    report=layer["signals"]["lip_seam"]
    assert report["after_px"] < .8*report["before_px"]
    assert report["control_after_px"] < report["control_before_px"]
    d=motion.offset(h,{"motion":layer})
    assert d[_LIPS[0][3],1] > .017 and d[_LIPS[1][2],1] < -.017
    assert not d[np.asarray(_LIDS[0][1])].any()
    assert tissue_guard.safe_step(h,b,d,[v["expression"]])
    assert not np.any(motion.offset(h,v))


@pytest.mark.parametrize("case",["side","masked","sparse","unordered","invalid","same","unilateral"])
def test_unsupported_or_invalid_curves_do_not_change_previous_pose(case):
    h,b,v,row=scene(45. if case=="side" else 0.,0. if case=="same" else .105)
    if case=="masked":row["weights"][80]=0.
    if case=="sparse":row["source"]="manual_sparse"
    if case=="unordered":row["xy"][191]=row["xy"][312]
    if case=="invalid":row["xy"][191][0]=float("nan")
    if case=="unilateral":
        _,_,_,target=scene(0.,.0)
        for chain in (lip_seam.UPPER,lip_seam.LOWER):
            for i in chain[5:]:row["xy"][i]=target["xy"][i]
    assert lip_seam.refine(h,b,v,row,None) is None


@pytest.mark.parametrize("kind",["outlier","blocked","interior","missing"])
def test_hidden_samples_and_discarded_corners_cannot_authorise_a_curve(monkeypatch,kind):
    h,b,v,row=scene()
    if kind=="outlier":
        v["large_residual_ids"]=[78]
    elif kind=="blocked":
        monkeypatch.setattr(lip_seam,"visible",lambda *a:np.zeros(len(h.ids),bool))
    elif kind=="interior":
        from portrait_fit import surface
        orig=surface.clear_rays
        def clear(screen,tri,query,*a,**kw):
            if len(query)<30:
                return np.zeros(len(query),bool)
            return orig(screen,tri,query,*a,**kw)
        monkeypatch.setattr(surface,"clear_rays",clear)
    else:
        row["weights"][61]=0.
    assert lip_seam.refine(h,b,v,row,None) is None


