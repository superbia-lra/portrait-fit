"""Recover a visibly misestimated opening in the local frame of the lips.

A large coarse pose residual is insufficient to drive motion. Require an
ordered, bilateral and visible arc, ordered outer borders, agreeing flanks
and improvement at the retained 3-D attachments. Never reuse a flagged
landmark to place a mouth corner or to modify neutral shape.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from . import lip_seam, link_guard
from .camera import project
from .detail_guard import _LIPS, _LIP_BORDERS
from .evidence import pose_yaw
from .surface import visible


_INNER = np.asarray([lip_seam.UPPER, lip_seam.LOWER])
_REQUIRED = (61,291,78,308,13,14,0,17)
_OUTER = ((37,267),(84,314))
_ERRORS = (KeyError,IndexError,TypeError,ValueError,OverflowError,FloatingPointError,np.linalg.LinAlgError)


def _pixels(row, selected):
    if (row.get("status")!="ok" or row.get("source") not in ("detector","detector_window")
            or row.get("option",{}).get("corrections")):
        return None
    xy,w = np.asarray(row["xy"],float),np.asarray(row["weights"],float)
    if (xy.shape!=(478,2) or w.shape!=(478,) or not np.isfinite(xy[selected]).all()
            or not np.isfinite(w[selected]).all() or np.any(w[selected]<.35)
            or np.min(xy[selected])<-.5 or np.any(xy[selected]>=[row["width"]-.5,row["height"]-.5])):
        return None
    return xy


def restrict_roll(h, base, camera, view, row, field, amount):
    """Stop a central lift from pulling both flanks away from observed lip corners.

    The two lateral pixels are checks on the *direction* of an existing
    action only. They cannot generate a new movement or push a lip down.
    """
    try:
        xy = _pixels(row, np.array([61,185,37,0,267,409,291,13,14]))
        flagged = set(view.get("large_residual_ids",()))
        if (xy is None or not set(_REQUIRED)<=set(view.get("used_ids",()))
                or flagged.intersection((185,409))
                or (flagged.intersection((61,78)) and flagged.intersection((291,308)))):
            return field
        uv,width = lip_seam._relative(xy[[185,409,13,14]],xy[[61,291]])
        if (width<52. or uv[3,1]-uv[2,1]<.07 or not -.05<uv[0,0]<.25
                or not .75<uv[1,0]<1.05 or max(abs(uv[:2,1]))>.16):
            return field
        pair = h.anchors(base)[[np.flatnonzero(h.ids==k)[0] for k in (61,291)]]
        ends = project(pair,*camera)
        if not .78<np.linalg.norm(ends[1]-ends[0])/width<1.24:
            return field
        arc,_ = lip_seam._relative(project(base[_LIP_BORDERS[0]],*camera),ends)
        # Compare only the two shoulders. A far-side fold can double back
        # near the corner. Neither sample is used as a depth constraint.
        if np.any(np.diff(arc[1:-1,0])<=0):
            return field
        y = np.interp(uv[:2,0],arc[1:-1,0],arc[1:-1,1])
        if not np.all((y-uv[:2,1])*np.sign(amount)<-.02):
            return field
        extent = (pair[1,0]-pair[0,0])*.5
        if extent<1.:
            return field
        x = abs(base[:,0]-pair[:,0].mean())/extent
        t = np.clip((x-.265)/.45,0.,1.)
        return field*(1.-t*t*(3.-2.*t))[:,None]
    except _ERRORS:
        return field


def _observed(view,row):
    if not set(_REQUIRED)<=set(view.get("used_ids",())) or abs(pose_yaw(view))>28.:
        return None
    xy = _pixels(row, np.r_[np.asarray(_REQUIRED),_INNER.ravel(),np.ravel(_OUTER)])
    if xy is None:
        return None
    corners = xy[[78,308]]
    uv,width = lip_seam._relative(xy[_INNER],corners)
    tips,_ = lip_seam._relative(xy[[61,291,0,17]],corners)
    gap = uv[1,:,1]-uv[0,:,1]
    if (width<52. or np.min(np.diff(uv[:,:,0],axis=1))<.011
            or np.max(abs(uv[:,:,1]))>.47 or np.max(abs(uv[0,:,0]-uv[1,:,0]))>.12
            or not 1.01<tips[1,0]-tips[0,0]<1.27 or max(abs(tips[:2,1]))>.13
            or min(tips[2:,0])<=.25 or max(tips[2:,0])>.75
            or tips[2,1]+.02>uv[0,5,1] or tips[3,1]-.02<uv[1,5,1]
            or not .125<gap[5]<.405 or np.max(gap)>.415 or np.min(gap)<-.005
            or np.min(gap[3:8])<.072 or np.ptp(gap[3:8])>.15
            or np.max(abs(np.diff(uv[:,1:-1,1],n=2,axis=1)))>.092
            or np.max(abs(np.diff(gap[1:-1],n=2)))>.105):
        return None
    # A corner or a highlight cannot stand in for a lip border crossing
    # inside the observed slit, even if the other side looks consistent.
    outer,_ = lip_seam._relative(xy[np.asarray(_OUTER)],corners)
    for line,samples,sign in zip(uv,outer,(1.,-1.),strict=True):
        x = samples[:,0]
        y = np.interp(x,line[:,0],line[:,1])
        if (not .025<x[0]<x[1]<.975
                or np.max(sign*(samples[:,1]-y))>max(.005,.55/width)):
            return None
    return uv[:,1:-1],width


def _strips(h,v,*,flank=.74):
    # Two independent skin strips. Damp motion towards each vermilion
    # border by surface distance, without bridging the air gap.
    a,b,c,d = lip_seam._modes(h,v)
    fields = np.asarray((a+flank*b,-c-flank*d))
    i,j = h.F.ravel(),np.roll(h.F,-1,axis=1).ravel()
    graph = csr_matrix((np.linalg.norm(v[i]-v[j],axis=1),(i,j)),shape=(len(v),)*2)
    for k,field in enumerate(fields):
        inner = dijkstra(graph,indices=_LIPS[k],directed=False,min_only=True)
        outer = dijkstra(graph,indices=_LIP_BORDERS[k],directed=False,min_only=True)
        t = np.divide(inner,outer+inner+1.e-8,out=np.ones_like(inner),where=np.isfinite(inner+outer))
        field[:,1] *= 1.-.81*t**1.33
    return fields


def _candidates(h,v,cam,uv,width,baseline,errors):
    fields = _strips(h,v)
    fit = lip_seam._FIT-1
    jac = np.array([(lip_seam._profile(h,v+.004*m,cam,uv)-baseline)*width/.004 for m in fields])
    gap = jac[:,1]-jac[:,0]
    a = np.concatenate((jac[:,:,fit].reshape(2,-1),1.38*gap[:,fit]),axis=1).T
    b = np.r_[errors[:,fit].ravel(),1.38*(errors[1]-errors[0])[fit]]
    g = a.T@a
    amp = np.maximum(0.,np.linalg.solve(g+np.eye(2)*(.065*np.trace(g)+.01),a.T@b))
    # Both margins, an equal split, or only one margin if its counterpart
    # is already well aligned. The guards see the complete four-zone sum.
    for x in (amp,np.full(2,amp.mean()),np.array([amp.sum(),0.]),np.array([0.,amp.sum()])):
        delta = np.einsum("i,ijk->jk",x,fields)
        peak = abs(delta).max()
        if peak<.028:
            continue
        delta *= min(.92,.191/peak)
        delta[abs(delta)<1.e-6] = 0.
        for amount in (1.,.82,.64,.48,.32,.22,.15):
            yield amount*delta


def _trial(h,beta,view,obs,parts):
    data = _observed(view,obs.row)
    if data is None:
        return None
    uv,width = data
    v = obs.base+sum(parts.values(),np.zeros_like(h.V))
    cam = obs.camera
    p = h.anchors(v)
    corners = project(p[[np.flatnonzero(h.ids==i)[0] for i in (78,308)]],*cam)
    if not .8<np.linalg.norm(corners[0]-corners[1])/width<1.23:
        return None
    mask = np.isin(h.ids,_REQUIRED)
    use = (h.roles=="lip")&obs.active
    active = set(h.ids[use])
    # Allow one flagged corner pair only when the visible outer lip still
    # anchors that flank. A count pooled over both sides can hide occlusion.
    if (use.sum()<6 or not {0,17}<=active
            or not active.intersection((37,84,61,78))
            or not active.intersection((267,314,291,308))
            or not ({61,78}<=active or {291,308}<=active)
            or not visible(h,v,*cam)[mask].all() or not lip_seam._clear(h,v,cam,uv)):
        return None
    baseline = lip_seam._profile(h,v,cam,uv)
    errors = (uv[:,:,1]-baseline)*width
    gd = errors[1]-errors[0]
    sides = [np.median(gd[:4]),np.median(gd[-4:])]
    if (min(sides)<max(1.2,.025*width) or min(sides)<.31*max(sides)
            or gd[4]<max(1.25,.026*width) or min(gd[2:7])<.013*width
            or max(gd)>.32*width or np.max(abs(errors))>.28*width):
        return None
    raw = np.linalg.norm(obs.pred-obs.target,axis=1)
    old = np.linalg.norm(project(p,*cam)-obs.target,axis=1)
    before = lip_seam._score(errors)
    fit,control = lip_seam._FIT-1,lip_seam._CONTROL-1

    def cost(a):
        return float(np.mean(a[control]))

    valid = []
    for correction in _candidates(h,v,cam,uv,width,baseline,errors):
        linked = v+correction
        err = (uv[:,:,1]-lip_seam._profile(h,linked,cam,uv))*width
        after = lip_seam._score(err)
        gap = err[1]-err[0]
        measured = np.linalg.norm(project(h.anchors(linked),*cam)-obs.target,axis=1)
        if (cost(after)>=cost(before)-.12 or np.mean(after[fit])>=np.mean(before[fit])-.12
                or np.max(after)>np.max(before)+.16 or abs(gap[4])>=gd[4]-.25
                or min(gap[2:7]) < -max(.25,.003*width)
                or np.max(abs(gap)-abs(gd))>.26
                or measured[use].mean()>=min(raw[use].mean(),old[use].mean())-1.e-6
                or measured[obs.active].mean()>=old[obs.active].mean()
                or np.max(abs(err)-abs(errors))>max(.6,.025*width)):
            continue
        valid.append((cost(after)+np.mean(after[fit])*.4,correction,gap,cost(after)))
    for _,correction,gap,newcost in sorted(valid,key=lambda t:t[0]):
        linked = v+correction
        layers = {**parts,"mouth":parts.get("mouth",0.)+correction}
        if (not visible(h,linked,*cam)[mask|obs.active].all()
                or not lip_seam._clear(h,linked,cam,uv)
                or not link_guard.step(h,beta,view,linked-obs.base)
                or not link_guard.safe(h,beta,view,layers)):
            continue
        return correction,dict(applied=True,aperture=True,curve=False,mode="visible_arc",
            control_before_px=cost(before),control_after_px=newcost,
            gap_before_px=float(gd[4]),gap_after_px=float(abs(gap[4])),
            signed_gap_after_px=float(gap[4]),width_px=float(width),
            peak_mm=float(abs(correction).max()*10.))
    return None


def solve(h,beta,view,obs,parts):
    try:
        with np.errstate(invalid="raise",divide="raise",over="raise"):
            return _trial(h,beta,view,obs,parts)
    except _ERRORS:
        return None


def _ordered(before,after):
    """Check the two continuous piecewise-linear lip margins in head space.

    The closure basis leaves X fixed. The union of both rows' breakpoints
    therefore includes each extremum of their Y separation.
    """
    if not all(np.array_equal(before[line,0],after[line,0]) for line in _LIPS):
        return False
    u,l = (before[line,0] for line in _LIPS)
    if any(np.any(np.diff(x)<=0.) for x in (u,l)):
        return False
    x = np.unique(np.r_[u,l])
    x = x[(x>=max(u[0],l[0])) & (x<=min(u[-1],l[-1]))]
    if not x.size:
        return False

    def gap(v):
        top,bot = (np.interp(x,v[line,0],v[line,1]) for line in _LIPS)
        return top-bot

    old = gap(before)
    return bool(np.all(gap(after)>=np.maximum(old*.15,np.minimum(.025,old))-1.e-8))


def _closed(view,row):
    """Both flanks must clearly support contact before considering closure."""
    if abs(pose_yaw(view))>22. or not set(_REQUIRED)<=set(view.get("used_ids",())):
        return None
    xy = _pixels(row,np.r_[np.asarray(_REQUIRED),_INNER.ravel(),np.ravel(_OUTER)])
    if xy is None or lip_seam._curves(view,row) is None:
        return None
    uv,width = lip_seam._relative(xy[_INNER],xy[[78,308]])
    tips,_ = lip_seam._relative(xy[[61,291,0,17]],xy[[78,308]])
    if (width<64. or not 1.01<tips[1,0]-tips[0,0]<1.27
            or max(abs(tips[:2,1]))>.13 or np.max(abs(tips[2:,0]-.5))>.24
            or tips[2,1]+.025>uv[0,5,1] or tips[3,1]-.025<uv[1,5,1]
            or np.max(abs(uv[0,:,0]-uv[1,:,0]))>.065
            or np.max(abs(np.diff(uv[:,:,1],n=2,axis=1)))>.08):
        return None
    outside,_ = lip_seam._relative(xy[np.array(_OUTER)],xy[[78,308]])
    for line,out,sign in zip(uv,outside,(1.,-1.),strict=True):
        x = out[:,0]
        if (not .025<x[0]<x[1]<.975
                or np.max(sign*(out[:,1]-np.interp(x,line[:,0],line[:,1])))>-.008):
            return None
    # Compare at common abscissae. Corner slope must not be mistaken for
    # an opening on an oblique view of a smiling or asymmetrical mouth.
    at = uv[:,1:-1,0].mean(0)
    samples = np.stack([np.column_stack((at,np.interp(at,r[:,0],r[:,1]))) for r in uv])
    gap = samples[1,:,1]-samples[0,:,1]
    if (np.min(gap)<-.009 or np.max(gap)>.024 or np.median(gap)>.012
            or np.median(gap[3:6])>.014 or gap[4]>.017):
        return None
    return samples,width


def _contact_fields(h,v):
    # The actual mouth corners and the cheeks are already accounted for.
    # Only contract the middle of each geodesically separated strip.
    fields = -_strips(h,v,flank=.45)
    for field,line in zip(fields,_LIPS,strict=True):
        extent = np.mean(abs(v[[line[0],line[-1]],0]))
        x = abs(v[:,0])/max(extent,1.)
        t = np.clip((.54-x)/.36,0.,1.)
        field[:,1] *= t*t*(3.-2.*t)*np.minimum(1.,.73+(x/.42)**2)
        field /= max(1.e-8,abs(field).max())
    return fields


def _contact(h,beta,view,obs,parts):
    evidence = _closed(view,obs.row)
    if evidence is None:
        return None
    uv,width = evidence
    use = obs.active & (h.roles=="lip")
    if not {61,291,78,308,13,14}<=set(h.ids[use]):
        return None
    v = obs.base+sum(parts.values(),np.zeros_like(h.V))
    cam = obs.camera
    mask = obs.active | np.isin(h.ids,_REQUIRED)
    corners = project(h.anchors(v)[[np.flatnonzero(h.ids==k)[0] for k in (78,308)]],*cam)
    if not .86<np.linalg.norm(corners[1]-corners[0])/width<1.16:
        return None
    baseline = lip_seam._profile(h,v,cam,uv)
    target = uv[:,:,1]
    gap = baseline[1]-baseline[0]
    delta = (gap-(target[1]-target[0]))*width
    if (delta[4]<max(2.5,.038*width) or np.min(delta[3:6])<max(1.5,.018*width)
            or np.max(gap)>.21 or np.min(gap)<-.005 or np.max(abs(baseline-target))>.17
            or not visible(h,v,*cam)[mask].all() or not lip_seam._clear(h,v,cam,uv)):
        return None
    raw = np.linalg.norm(obs.pred-obs.target,axis=1)
    current = np.linalg.norm(project(h.anchors(v),*cam)-obs.target,axis=1)
    fields = _contact_fields(h,v)
    if np.max(abs(h.anchors(fields[0]+fields[1])[np.isin(h.ids,(61,291,78,308))]))>1.e-6:
        return None
    fit,control = lip_seam._FIT-1,lip_seam._CONTROL-1
    before = lip_seam._score((baseline-target)*width)
    changes = [(lip_seam._profile(h,v+.004*m,cam,uv)-baseline)*width/.004 for m in fields]
    response = np.array([(d[0]-d[1])[4] for d in changes])
    if np.min(response)<=0.:
        return None
    candidates = []
    # Favor the margin whose position needs the greater correction. Search
    # feasible alternatives only within the original two-millimetre budget.
    for share in (.25,.4,.5,.6,.75):
        ideal = np.minimum(.196,delta[4]*np.array([share,1.-share])/response)
        for step in (1.,.88,.72,.54,.37,.23):
            change = np.einsum("i,ijk->jk",step*ideal,fields)
            trial = v+change
            if not _ordered(v,trial):
                continue
            y = lip_seam._profile(h,trial,cam,uv)
            newgap = y[1]-y[0]
            err = (y-target)*width
            after = lip_seam._score(err)
            residual = err[1]-err[0]
            if (np.any(newgap<np.minimum(gap,.15*gap)-1.e-6)
                    or np.mean(after[control])>=np.mean(before[control])-.1
                    or np.mean(after[fit])>=np.mean(before[fit])-.1
                    or abs(residual[4])>=delta[4]-.4
                    or np.max(abs(residual)-abs(delta))>.25
                    or np.mean(abs(err))>=np.mean(abs(baseline-target))*width):
                continue
            measured = np.linalg.norm(project(h.anchors(trial),*cam)-obs.target,axis=1)
            if (measured[use].mean()>=min(current[use].mean(),raw[use].mean())-1.e-5
                    or measured[obs.active].mean()>=current[obs.active].mean()):
                continue
            candidates.append((np.mean(after),change,after,residual))
    for _,change,after,residual in sorted(candidates,key=lambda t:t[0]):
        trial = v+change
        layers = {**parts,"mouth":parts.get("mouth",0.)+change}
        if (not visible(h,trial,*cam)[mask].all() or not lip_seam._clear(h,trial,cam,uv)
                or not link_guard.step(h,beta,view,trial-obs.base)
                or not link_guard.safe(h,beta,view,layers)):
            continue
        return change,dict(applied=True,aperture=True,curve=False,mode="lip_contact",
            control_before_px=float(np.mean(before[control])),control_after_px=float(np.mean(after[control])),
            gap_before_px=float(delta[4]),gap_after_px=float(abs(residual[4])),
            signed_gap_after_px=float(-residual[4]),width_px=float(width),
            peak_mm=float(abs(change).max()*10.))
    return None


def contact(h,beta,view,obs,parts):
    try:
        with np.errstate(invalid="raise",divide="raise",over="raise"):
            return _contact(h,beta,view,obs,parts)
    except _ERRORS:
        return None
