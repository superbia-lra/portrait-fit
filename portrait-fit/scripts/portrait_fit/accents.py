"""Removable grayscale contrast for close inspection, never an albedo map.

Only ratios and short brow profiles leave the sampler. They can describe lighting or
makeup and must not be used to infer shape. Never transmit images or patches.
"""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import store
from .appearance import intersect, _SIDES
from .detail_guard import _LIDS, _LIPS, _LIP_BORDERS, _SKIN
from .image_io import _decode


def _load(row):
    raw=str(row.get("path") or "")
    if not raw or raw.replace("\\","/").startswith("//") or not row.get("sha256"):
        return None
    try:
        content=Path(raw).read_bytes()
        if sha256(content).hexdigest()!=row["sha256"]:
            return None
        rgb,_=_decode(content,row.get("transform",{}).get("mirror"))
        return rgb if rgb.shape==(row["height"],row["width"],3) else None
    except (OSError,ValueError,TypeError):
        return None


def _luminance(rgb,points):
    xy=np.rint(points).astype(int).reshape(-1,2)
    if np.any(xy<0) or np.any(xy>=rgb.shape[1::-1]):
        return None
    return rgb[xy[:,1],xy[:,0]] @ [.213,.715,.072]


def _tone(signal,skin,q):
    if skin is None or signal is None:
        return None
    ref=np.median(skin)
    if ref<44 or ref>246 or np.median(abs(skin-ref))>ref*.28:
        return None
    return float(np.clip(1-np.percentile(signal,q)/ref,0.,1.))


def _eye(rgb,xy,ok,indices):
    if not ok[indices].all():
        return None
    p=xy[indices]
    across=p[1]-p[0]
    span=np.linalg.norm(across)
    if span<28:
        return None
    down=across[::-1]*[-1,1]
    up,low=p[2:7],p[7:]
    if np.median((low-up)@down)<.115*span**2:
        return None
    ref=_luminance(rgb,np.vstack([up-.126*down,low+.153*down]))
    def measure(curve,q):
        near=curve[:,None,:]+np.linspace(-.038,.028,9)[None,:,None]*down
        return _tone(_luminance(rgb,near),ref,q)
    a,b=measure(up,25),measure(low,35)
    if a is not None and b is not None:
        return a,b
    return None


def _lips(rgb,xy,ok):
    if not ok[[61,291,0,13,14,17,37,267,84,314]].all():
        return None
    across=xy[291]-xy[61]
    w=np.linalg.norm(across)
    if w<42:
        return None
    down=across[::-1]*[-1.,1.]
    if min((xy[13]-xy[0])@down,(xy[17]-xy[14])@down)<.045*w*w:
        return None
    upper=xy[[37,0,267]]
    lower=xy[[84,17,314]]
    ref=_luminance(rgb,np.vstack([upper-.064*down,lower+.075*down]))
    patches=np.vstack([.54*upper+.46*xy[13],.56*lower+.44*xy[14]])
    return _tone(_luminance(rgb,patches),ref,50)


def _brow_strip(rgb,xy,ok,ids):
    """Five robust profiles across a forehead. Reject gradients, hair and deep shade."""
    if not ok[ids].all():
        return None
    center=.5*(xy[ids[:5]]+xy[ids[5:]])
    across=center[-1]-center[0]
    if np.linalg.norm(across)<36:
        return None
    down=across[::-1]*[-1.,1.]*np.sign(across[0])
    t=np.linspace(-.20,.20,41)
    points=(center[:,None,None,:]+t[None,:,None,None]*down+
            np.linspace(-.037,.037,7)[None,None,:,None]*across)
    lum=_luminance(rgb,points)
    if lum is None:
        return None
    lum=np.median(lum.reshape(5,len(t),7),axis=2)
    # Detrend between the local skin samples. No pixel coordinates or image
    # samples leave this function. A smooth lighting gradient has no peak.
    top,bottom=(np.median(p,axis=1) for p in (lum[:,:5],lum[:,-5:]))
    ref=.5*(top+bottom)[:,None]+(bottom-top)[:,None]*t/.36
    deficit=np.maximum(0.,1.-lum/np.maximum(1.,ref))
    deficit=(2*deficit[:,1:-1]+deficit[:,:-2]+deficit[:,2:])*.25
    t=t[1:-1]
    peak=deficit[:,abs(t)<.095].max(axis=1)
    w=np.maximum(0.,deficit-.34*peak[:,None])*np.maximum(0.,1.-(t/.17)**4)
    w/=np.maximum(.001,w.sum(axis=1,keepdims=True))
    shift=w@t
    width=3.25*np.sqrt(np.sum(w*(t-shift[:,None])**2,axis=1))
    good=((peak>.115)&(np.minimum(top,bottom)>45.)&(abs(shift)<.089)&
          (abs(top-bottom)<.44*np.maximum(top,bottom))&(width>.037)&(width<.203))
    if good[1:4].sum()<2:
        return None
    # Endpoints are frequently buried under hair. Interpolate them from the
    # closest sound measurement, then taper the rendered ribbon separately.
    k=np.arange(5)
    return np.array([np.interp(k,k[good],x[good]) for x in (shift,width,peak)])


def _brow_pool(groups):
    count=sum(map(len,groups.values()))
    if count<2:
        return None
    items=np.stack([np.median(values,axis=0) for values in groups.values()])
    med=np.median(items,axis=0)
    if np.median(abs(items[:,0]-med[0]))>.034:
        return None
    # Smoothing the short profile avoids five stylized notches along the arch.
    vals=np.pad(med,((0,0),(1,1)),mode="edge")
    shift,width,contrast=.25*(vals[:,:-2]+2*vals[:,1:-1]+vals[:,2:])
    return dict(shift=np.round(np.clip(shift,-.047,.047),5).tolist(),
                width=np.round(np.clip(width,.065,.18),5).tolist(),
                contrast=np.round(np.clip(contrast,.15,.67),5).tolist(),views=count)


def measure(rows,views,*,loader=_load):
    """Legacy three-ratio result for the detachable grayscale material."""
    return study(rows,views,loader=loader)[0]


def study(rows,views,*,loader=_load):
    """Photometric evidence only. One photo per hash, each group one vote."""
    samples=defaultdict(lambda:defaultdict(list))
    profiles=defaultdict(list)
    seen=set()
    count=0
    for v in views:
        row=rows[v["index"]]
        token=row.get("pixel_hash") or row.get("sha256")
        if (row.get("status")!="ok" or row.get("source") not in ("detector","detector_window")
                or abs(v.get("yaw",90))>29. or not token or token in seen):
            continue
        seen.add(token)
        xy=np.asarray(row["xy"],float)
        if xy.shape!=(478,2):
            continue
        ok=(np.asarray(row["weights"])>0)&np.isin(np.arange(len(xy)),v.get("used_ids",()))
        ok &= np.isfinite(xy).all(1)
        rgb=loader(row)
        if rgb is None:
            continue
        group=store.group_id(row)
        if abs(v.get("yaw",90))<=20.:
            l,r=(_brow_strip(rgb,xy,ok,ids) for ids in _SIDES)
            if (l is not None and r is not None and np.median(abs(l[0]-r[0]))<.045
                    and np.median(abs(l[2]-r[2]))<.27):
                profiles[group].append((l+r)*.5)
        a=_eye(rgb,xy,ok,[33,133,161,160,159,158,157,163,144,145,153,154])
        b=_eye(rgb,xy,ok,[362,263,388,387,386,385,384,390,373,374,380,381])
        lips=_lips(rgb,xy,ok)
        if a and b and max(abs(a[0]-b[0]),abs(a[1]-b[1]))<.33:
            samples["upper"][group].append(.5*(a[0]+b[0]))
            samples["lower"][group].append(.5*(a[1]+b[1]))
        if lips is not None:
            samples["lips"][group].append(lips)
        if (a and b) or lips is not None:
            count+=1
        del rgb
    def aggregate(name,limit,factor):
        groups=samples[name]
        if sum(map(len,groups.values()))<2:
            return 0.
        values=[np.median(v) for v in groups.values()]
        pooled=float(np.median(values))
        if pooled<.075 or np.median(abs(np.array(values)-pooled))>.18:
            return 0.
        return round(min(limit,pooled*factor),4)
    vals=dict(upper=aggregate("upper",.65,1.07),lower=aggregate("lower",.31,.69),
              lips=aggregate("lips",.34,.87))
    return (dict(**vals,samples=count) if any(vals.values()) else None),_brow_pool(profiles)


@lru_cache(maxsize=2)
def _mouth_region(n,quad):
    """Two closed edge loops isolate the exposed lip and inner oral surface."""
    f=np.frombuffer(quad,dtype="<i4").reshape(-1,4)
    border=_LIP_BORDERS[0]+_LIP_BORDERS[1]+[404,1358,1359,423,422,1392,424,2589,3476,3477,2608,2607,3510,2609]
    inside=_LIPS[0]+_LIPS[1]+[444,1363,432,431,1388,433,2629,3481,2617,2616,3506,2618]
    a,b=f.ravel(),np.roll(f,-1,axis=1).ravel()
    use=~(np.isin(a,border+inside)|np.isin(b,border+inside))
    adj=csr_matrix((np.ones(use.sum()),(a[use],b[use])),shape=(n,n))
    _,labels=connected_components(adj)
    band=np.isin(labels,labels[[468,494]])
    cavity=labels==labels[520]
    if band[0] or cavity[0] or band.sum()>300 or cavity.sum()>650:
        raise ValueError("唇缘分区与当前拓扑不相容")
    return border,inside,band,cavity


def mask(h,settings):
    """Return one gray multiplier per cage vertex, for the optional study only."""
    if settings is None:
        return None
    u,l,m=(float(settings[k]) for k in ("upper","lower","lips"))
    if not (0<=u<=.65 and 0<=l<=.31 and 0<=m<=.34):
        raise ValueError("五官明暗值超出范围")
    weights=np.ones(len(h.V))
    if m:
        border,inside,band,cavity=_mouth_region(len(h.V),h.F.astype("<i4").tobytes())
        weights[border]=1.-.44*m
        weights[band]=1.-m
        weights[inside]=1.-1.15*m
        weights[cavity]=.48
    # One exposed upper ribbon, thinner lower margin, no invented eyelid folds.
    for (upper,lower),outer in zip(_LIDS,_SKIN):
        for row,tone in ((upper,u),(lower,l)):
            weights[row[1:-1]]=1.-tone
            for vertex in row[1:-1]:
                near=h.F[(h.F==vertex).any(axis=1)]
                selected=np.intersect1d(outer,near)
                weights[selected]=np.minimum(weights[selected],1.-.62*tone)
    return weights


def follow(h,beta,view,guide):
    """Map the neutral brow to a posed surface without moving the actual skin."""
    if guide is None:
        return None
    base=h.deform(beta)
    pose=h.deform(beta,view["expression"])
    if np.array_equal(pose,base):
        return guide
    tri=np.vstack([h.F[:,[0,1,2]],h.F[:,[0,2,3]]])
    source=np.column_stack([base[:,:2],1.e6-base[:,2]])
    shift=intersect(tri,source,pose-base,guide["V"][:,:2])
    if not np.isfinite(shift).all():
        return None
    return dict(guide,V=guide["V"]+shift)
