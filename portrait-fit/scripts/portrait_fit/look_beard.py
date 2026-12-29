"""Estimate facial hair conservatively from the single appearance reference."""
import cv2
import numpy as np

from .camera import project
from .look_sample import smooth,linear

STYLES=("auto","none","moustache","goatee","short","full")


def _sample_patch(sam, line_a, line_b, halfwidth, levels):
    xx,yy=np.meshgrid(np.linspace(-1.,1.,72),np.linspace(*levels,22))
    pts=line_a+(line_b-line_a)*yy[...,None]+xx[...,None]*halfwidth
    margin=np.minimum(pts,np.asarray(sam.rgb.shape[1::-1])-1.-pts)
    if (margin.min(axis=2)>0).mean()<.90:
        return None
    return cv2.remap(sam.rgb,pts.astype("f"),None,cv2.INTER_LINEAR).astype(float)


def evidence(sam,stats):
    """Avoid treating a shadow on the upper lip, or long temple hair alone, as a full beard."""
    xy=sam.xy
    ids=[61,291,0,2,17,152,172,397]
    across=xy[291]-xy[61]
    if not np.isfinite(xy[ids]).all() or np.linalg.norm(across)<41:
        return {}
    zones={
        "upper":(xy[2],xy[0],across*.37,(.22,.85)),
        "chin":(xy[17],xy[152],across*.33,(.34,.84)),
        "left":(xy[61],xy[172],(xy[152]-xy[17])*.26,(.28,.83)),
        "right":(xy[291],xy[397],(xy[152]-xy[17])*.26,(.28,.83)),
    }
    lum=np.array([.299,.587,.114])
    base=max(30.,stats["face"]@lum)
    out={}
    for name,args in zones.items():
        patch=_sample_patch(sam,*args)
        if patch is None:
            continue
        gray=patch@lum
        out[name]=dict(dark=round(float((gray<base*.64).mean()),4),
                       high=round(float(np.percentile(gray,93)/base),4),
                       grain=round(float(np.median(np.abs(gray-cv2.GaussianBlur(gray,(5,5),1.35)))/base),4),
                       color=np.percentile(patch,23,axis=(0,1)).tolist())
    return out


def choose(sam,stats,yaw,requested="auto",stubble=0.):
    if requested not in STYLES or (requested!="auto" and stubble>0.):
        raise ValueError("长胡须和短胡茬请分开指定")
    zones=evidence(sam,stats)
    style=requested
    if requested=="auto":
        style="none"
        if stubble>0:
            style="stubble"
        elif len(zones)==4 and abs(yaw)<29.:
            upper,chin,left,right=[zones[n] for n in ("upper","chin","left","right")]
            both=min(left["dark"],right["dark"])
            grain=max(z["grain"] for z in zones.values())
            if upper["dark"]>.34 and chin["dark"]>.31 and grain>.023:
                style="full" if both>.20 else "goatee"
            elif upper["dark"]>.65 and upper["grain"]>.054:
                style="moustache"
    color=np.array(stats["hair"])
    if style not in ("none","stubble") and zones:
        active=[z["color"] for z in zones.values() if z["dark"]>.24]
        if active:
            color=.83*np.median(active,axis=0)+.17*color
    tint=np.clip(linear(color)*.54,[.009,.006,.004],[.35,.30,.26])
    streaks=[z["high"] for z in zones.values() if z["dark"]>.46]
    grey=np.clip((np.median(streaks)-.699)*1.84,.0,.25) if streaks else .0
    return dict(style=style,detected=requested=="auto" and stubble==0.,
                tint=tint.tolist(),grey=float(grey),
                evidence={key:rec["dark"] for key,rec in zones.items()})


def support(head,positions,ref,sam,stats):
    """Per-vertex support on visible lower face only. Scalp measurements never see test views."""
    from .surface import clear_rays, _screen
    k,r,t=[np.asarray(ref[k],float) for k in ("K","R","t")]
    screen=_screen(positions,k,r,t)
    tri=np.vstack((head.F[:,[0,1,2]],head.F[:,[0,2,3]]))
    seen=clear_rays(screen,tri,screen,tolerance=.080)
    rgb=sam.rgb.astype("f")
    gray=rgb@np.array([.299,.587,.114],"f")
    base=float(np.asarray(stats["face"])@[.299,.587,.114])
    confidence=smooth(gray/max(32.,base),.92,.42)
    confidence=cv2.GaussianBlur(confidence,(0,0),max(.9,.23*sam.scale))
    uv=project(positions,k,r,t).astype("f")
    val=cv2.remap(confidence,uv[:,None,:],None,cv2.INTER_LINEAR)[:,0]
    ok=seen & (uv>1.).all(1) & (uv<np.asarray(sam.rgb.shape[1::-1])-2).all(1)
    # A missing side is not an observed absence.
    return np.where(ok,val,.55).astype("f")
