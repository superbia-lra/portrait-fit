"""Fit residual inner-lip curvature without mistaking opening for a smile.

This stage works after the v0.3 pose and its lip gap. The seam is expressed
relative to the two projected mouth corners. A change in the mean curve
moves both rims, and a change in the gap moves them apart. The alternating
samples screen the proposal and are not external validation points.
"""
import numpy as np

from . import lip_seam
from .detail_guard import _LIPS


def _cost(e):
    return .60*abs(e.mean(axis=0))+.40*abs(e[1]-e[0])


def _consistent(signal, width):
    sides = np.array([np.median(signal[:4]),np.median(signal[-4:])])
    return (sides.prod()>0. and min(abs(sides))>=max(.45,width*.007)
            and min(abs(sides))>=.27*max(abs(sides))
            and abs(signal[4])<width*.20 and np.ptp(signal)<width*.22)


def _basis(h,base):
    a,b,c,d = lip_seam._modes(h,base)
    # Keep the corner itself anchored. The old lip seam modes each follow
    # one skin row, including the curved inner surface, in model space.
    middle = a+c+.76*(b+d)
    gap = .5*(b-d)
    x = np.minimum(1.,abs(base[:,0])/max(1.,np.mean(abs(base[_LIPS[1]][[0,-1],0]))))
    for field in (middle,gap):
        field[:,1] *= 1.-x**6
        field[np.linalg.norm(field,axis=1)<1.e-4] = 0.
    return middle,gap


def _solve(h,base,camera,active,view,row):
    if not set((61,291,78,308,13,14))<=set(h.ids[active]):
        return None
    data = lip_seam._curves(view,row)
    if data is None:
        return None
    uv,width = data
    baseline = lip_seam._profile(h,base,camera,uv)
    e = (uv[:,:,1]-baseline)*width
    signals = (e.mean(axis=0),e[1]-e[0])
    allowed = [_consistent(s,width) for s in signals]
    if not any(allowed) or abs(e).max()>.23*width:
        return None
    if not lip_seam._clear(h,base,camera,uv):
        return None
    modes = [d for d,ok in zip(_basis(h,base),allowed) if ok]
    fit,control = lip_seam._FIT-1,lip_seam._CONTROL-1
    before = _cost(e)
    deriv = [(lip_seam._profile(h,base+.005*d,camera,uv)-baseline)*width/.005 for d in modes]
    a = np.stack(deriv)[:,:,fit].reshape(len(modes),-1).T
    residual = e[:,fit].ravel()
    amp = np.zeros(len(modes))
    for _ in range(3):
        w = np.minimum(1.,max(.7,width*.018)/np.maximum(1.e-6,abs(residual-a@amp)))
        g = a.T@(w[:,None]*a)
        amp = np.linalg.solve(g+np.eye(len(modes))*(.085*np.trace(g)+.04),a.T@(w*residual))
    proposal = np.einsum("i,ijk->jk",amp,np.stack(modes))
    peak = abs(proposal).max()
    if peak<.016:
        return None
    proposal *= min(.92,.112/peak)
    for step in (1.,.65,.36):
        delta = proposal*step
        final = lip_seam._profile(h,base+delta,camera,uv)
        err = (uv[:,:,1]-final)*width
        after = _cost(err)
        if (np.mean(after[fit])>=np.mean(before[fit])-.035
                or np.mean(after[control])>=np.mean(before[control])-.035
                or np.max(after)>np.max(before)+.17
                or np.max(abs(err[1]-err[0]))>np.max(abs(e[1]-e[0]))+.22
                or not lip_seam._clear(h,base+delta,camera,uv)):
            continue
        return delta,dict(applied=True,curve=bool(allowed[0]),aperture=bool(allowed[1]),
                          control_before_px=float(np.mean(before[control])),
                          control_after_px=float(np.mean(after[control])))
    return None


def solve(h,base,camera,active,view,row):
    try:
        return _solve(h,base,camera,active,view,row)
    except (KeyError,IndexError,TypeError,ValueError,OverflowError,np.linalg.LinAlgError):
        return None
