"""Static lip-rim refinement in the coordinate frame of the commissures.

The unbound landmarks are pixels on two curves, not 3-D vertex indices.
Use disjoint alternating samples for fitting and a consistency check. All
responses go to the individual view. No lip data changes the neutral fit.
"""
import numpy as np
from scipy.sparse import csr_matrix

from . import motion, surface, tissue_guard
from .camera import project
from .detail_guard import _LIPS
from .evidence import pose_yaw
from .mimic import _band
from .surface import visible


UPPER = (78,191,80,81,82,13,312,311,310,415,308)
LOWER = (78,95,88,178,87,14,317,402,318,324,308)
_FIT = np.array([1,3,5,7,9])
_CONTROL = np.array([2,4,6,8])


def _relative(points, ends):
    across = ends[1]-ends[0]
    width = np.linalg.norm(across)
    if width < 38.:
        raise ValueError
    basis = np.array((across, across[::-1]*[-1.,1.]))/width**2
    return (points-ends[0])@basis.T, width


def _curves(view,row):
    all_ids = np.asarray([UPPER,LOWER])
    weights = np.asarray(row["weights"])
    xy = np.asarray(row["xy"],float)
    if (row.get("status")!="ok" or row.get("source") not in ("detector","detector_window")
            or xy.shape!=(478,2) or weights.shape!=(478,) or abs(pose_yaw(view))>28
            or not {78,308,13,14,61,291}<=set(view.get("used_ids",()))
            or not np.all(weights[[61,291]]>.1)
            or set(view.get("large_residual_ids",())) & {*UPPER,*LOWER,61,291}
            or not np.all(weights[all_ids]>.1) or not np.isfinite(xy[all_ids]).all()
            or (xy[all_ids]<-.5).any() or (xy[all_ids]>=[row["width"]-.5,row["height"]-.5]).any()):
        return None
    uv,width = _relative(xy[all_ids],xy[[78,308]])
    if (np.min(np.diff(uv[:,:,0],axis=1)) < .011 or abs(uv[:,:,1]).max() > .47
            or np.max(abs(uv[0,:,0]-uv[1,:,0]))>.14):
        return None
    gap=uv[1,:,1]-uv[0,:,1]
    if np.min(gap)<-.012 or np.max(gap)>.39 or np.ptp(gap[3:8])>.18:
        return None
    return uv[:,1:-1],width


def _profile(h,v,camera,uv):
    projected = project(v,*camera)
    corners = project(h.anchors(v)[[np.flatnonzero(h.ids==k)[0] for k in (78,308)]],*camera)
    curves = []
    for line,target in zip(_LIPS,uv):
        model,width = _relative(projected[line],corners)
        if ((np.diff(model[:,0])<=.0005).any()
                or model[0,0] > target[0,0]+.035 or model[-1,0] < target[-1,0]-.035):
            raise ValueError
        curves.append(np.interp(target[:,0],model[:,0],model[:,1]))
    return np.array(curves)


def _clear(h,v,camera,uv):
    """Test the actual sampled parts of each rim, not the hidden slit ends."""
    tri=surface._topology(h.F.astype(np.int32,copy=False).tobytes(),len(v))[0]
    screen=surface._screen(v,*camera)
    corners=project(h.anchors(v)[[np.flatnonzero(h.ids==k)[0] for k in (78,308)]],*camera)
    for line,target in zip(_LIPS,uv):
        projected=screen[line]
        model,_=_relative(projected[:,:2],corners)
        if np.any(np.diff(model[:,0])<=.0005):
            return False
        at=target[:,0]
        points=np.stack([np.interp(at,model[:,0],p) for p in
                         (projected[:,0],projected[:,1],1./projected[:,2])],axis=1)
        points[:,2]=1./points[:,2]
        if not surface.clear_rays(screen,tri,points,tolerance=.05).all():
            return False
    return True


def _modes(h, v):
    a,b=h.F.ravel(),np.roll(h.F,-1,axis=1).ravel()
    graph=csr_matrix((np.linalg.norm(v[a]-v[b],axis=1),(a,b)),shape=(len(v),len(v)))
    shapes=[]
    for line in _LIPS:
        # Symmetric response, constrained to the skin on its own side of the
        # seam. A slide of the whole mouth cannot produce the target signal.
        x=abs(v[:,0])/np.maximum(1.,abs(v[line[0],0])*.5+abs(v[line[-1],0])*.5)
        envelope=np.maximum(0.,1.-x**6)*_band(graph,line,1.90)
        for ctrl in (np.exp(-(x/.43)**2), np.exp(-((x-.64)/.34)**2)):
            d=np.zeros_like(v)
            d[:,1]=ctrl*envelope
            shapes.append(d)
    # Fair on the cage, twice, so a response diffuses around the rim.
    # This reduces local shear on narrow corner quads without moving the
    # opposite lip through mere 3-D proximity.
    smooth=csr_matrix((1./np.bincount(a)[a],(a,b)),shape=graph.shape)
    result=np.asarray(shapes)
    y=result[:,:,1].T
    for _ in range(2):
        y=.43*y+.57*(smooth@y)
    result[:,:,1]=y.T
    return result


def _score(err):
    # Prefer correct aperture over chasing the apparent height of a contour.
    return .72*np.abs(err[1]-err[0])+.28*np.mean(np.abs(err),axis=0)


def _fit(h,beta,view,row,prior):
    data = _curves(view,row)
    if data is None:
        return prior
    uv,width=data
    old=motion.offset(h,dict(motion=prior))
    v=h.deform(beta,view["expression"])+old
    camera=[np.asarray(view[k],float) for k in ("K","R","t")]
    baseline=_profile(h,v,camera,uv)
    target=uv[:,:,1]
    diff=(target-baseline)*width
    train=_FIT-1
    check=_CONTROL-1
    before=_score(diff)
    # No photographic evidence to change a subpixel slit. Require the two
    # flanks to open (or close) together. Lopsided shadows do not qualify.
    aperture=diff[1]-diff[0]
    sides=np.array([aperture[train[:2]].mean(),aperture[train[-2:]].mean()])
    if (sides.prod()<=0 or np.min(abs(sides))<max(.53, .009*width)
            or np.min(abs(sides))<.26*np.max(abs(sides))
            or np.mean(before[train])<.55 or np.max(abs(aperture))>width*.24):
        return prior
    modes=_modes(h,v)
    deriv=np.array([(_profile(h,v+.005*mode,camera,uv)-baseline)*width/.005
                    for mode in modes])
    a=deriv[:,:,train].reshape(len(modes),-1).T
    b=diff[:,train].ravel()
    # The damped solution is shared between both flanks. No per-pixel edit.
    lam=.032*np.sum(a*a)/len(modes)
    if lam<.01:
        return prior
    x=np.linalg.solve(a.T@a+lam*np.eye(len(modes)),a.T@b)
    d=np.einsum("i,ijk->jk",x,modes)
    magnitude=np.max(np.abs(d))
    if magnitude < .014:
        return prior
    d*=min(.92,.185/magnitude)
    d[np.abs(d)<1.e-5] = 0.
    active=np.isin(h.ids,(61,291,13,14,78,308))
    if not visible(h,v,*camera)[active].all() or not _clear(h,v,camera,uv):
        return prior
    for factor in (1.,.76,.52,.34,.21):
        change=d*factor
        action=old+change
        if (np.max(np.linalg.norm(action,axis=1))>.20
                or not tissue_guard.safe_step(h,beta,action,[view["expression"]])):
            continue
        after=_score((target-_profile(h,v+change,camera,uv))*width)
        if (np.mean(after[train])>=np.mean(before[train])-.045
                or np.mean(after[check])>=np.mean(before[check])-.045
                or after[4]>before[4]+.32 or after.max()>before.max()+.05
                or not visible(h,v+change,*camera)[active].all()
                or not _clear(h,v+change,camera,uv)):
            continue
        signals=dict((prior or {}).get("signals",{}))
        signals["lip_seam"]=dict(before_px=float(np.mean(before[train])),
                 after_px=float(np.mean(after[train])),
                 control_before_px=float(np.mean(before[check])),
                 control_after_px=float(np.mean(after[check])),
                 peak_mm=float(np.max(abs(change))*10))
        ids=np.flatnonzero(np.any(action!=0.,axis=1))
        return dict(schema="motion-1",topology=h.fingerprint,
                    signals=signals,indices=ids.tolist(),offsets=action[ids].tolist())
    return prior


def refine(h,beta,view,row,prior):
    """Poor curve sampling cannot invalidate an already accepted action."""
    try:
        return _fit(h,beta,view,row,prior)
    except (TypeError,KeyError,ValueError,IndexError,OverflowError,np.linalg.LinAlgError):
        return prior

