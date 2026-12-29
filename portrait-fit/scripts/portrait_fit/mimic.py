"""Small, reversible eyelid and lip actions for a photograph's static snapshot.

Only individual photo views carry these offsets. The neutral head and the scored
comparison always use the unmodified expression basis, even when a view is open.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .camera import project
from .detail_guard import _LIPS, _LIDS, safe_step
from .evidence import pose_yaw


def offset(h,view):
    d=np.zeros_like(h.V)
    p=view.get("pose")
    if p is None:
        return d
    try:
        idx=np.asarray(p["indices"])
        values=np.asarray(p["offsets"],float)
        if (p["topology"]!=h.fingerprint or p["schema"]!="view-1" or idx.ndim!=1 or not len(idx)
                or idx.dtype.kind not in "iu" or idx.min()<0 or idx.max()>=len(d)
                or not np.all(idx[1:]>idx[:-1]) or values.shape!=(len(idx),3)
                or not np.isfinite(values).all() or np.linalg.norm(values,axis=1).max()>.380001):
            raise ValueError
        d[idx]=values
    except (KeyError,TypeError,IndexError,ValueError,OverflowError) as exc:
        raise ValueError("静态表情修正与当前头模不相容") from exc
    return d


def _band(graph,indices,limit):
    # Distance is measured along the skin. The two sides of a slit may be
    # adjacent in space but remain separate on the cage.
    d=dijkstra(graph,indices=indices,min_only=True,limit=limit)
    u=np.minimum(d/limit,1.)
    return (1-u*u)**3


def _gap(xy,corners,top,bottom):
    along=xy[corners[1]]-xy[corners[0]]
    span=np.linalg.norm(along)
    down=np.array([-along[1],along[0]])/max(.1,span)
    return (xy[list(bottom)]-xy[list(top)])@down,span


def _difference(target,pred,scale,active,corners,upper,lower,is_eye):
    if not all(active[j] for j in (*corners,*upper,*lower)):
        return None
    observed,w=_gap(target,corners,upper,lower)
    model,base_w=_gap(pred,corners,upper,lower)
    if (min(w,base_w)<(25 if is_eye else 34) or not .7*base_w<w<1.32*base_w or
            np.min(observed)<-.08*scale or np.max(observed)>(1.7 if is_eye else 1.65)*scale):
        return None
    differences=(observed-model)/scale
    if is_eye and (np.median(observed)<.28*scale or np.ptp(differences)>.205):
        return None
    gap=float(np.median(differences))
    if abs(gap)<(.052 if is_eye else .066):
        return None
    # Preserve visible separation at a closing lip or eyelid.
    close=max(0.,float(np.min(model))/scale-(.23 if is_eye else .022))
    return max(-close,gap)


def _smile(target,pred,scale,active,view):
    ids=[61,291,78,308,13,14]
    if abs(pose_yaw(view))>32 or not active[ids].all():
        return None
    if np.linalg.norm(target[61]-target[291]) < 42:
        return None
    # Use the projected horizontal face axis. Requiring the two sides and
    # the adjacent inner corners to agree prevents one occluded corner
    # from lifting the entire smile.
    right=np.mean(pred[[291,308]],axis=0)-np.mean(pred[[61,78]],axis=0)
    down=np.array([-right[1],right[0]])/max(.1,np.linalg.norm(right))
    error=(target-pred)@down/scale
    rise=np.mean(error[[13,14]])-error[[61,291,78,308]]
    if (np.ptp(rise)>.265 or np.max(abs(rise))>.52 or
            np.min(rise)<0.<np.max(rise) or abs(np.median(rise))<.061):
        return None
    return float(np.clip(.83*np.median(rise),-.18,.195))


def _corners(h,graph,v,rise):
    seeds=h.tri[np.isin(h.ids,[61,291,78,308])].ravel()
    taper=np.clip((np.abs(v[:,0])-.58)/1.24,0.,1.)
    w=_band(graph,seeds,2.52)*taper**2*(3.-2.*taper)
    d=np.zeros_like(v)
    d[:,1]=w*rise
    return d


def _mouth(h,graph,v,gap):
    amount=np.clip(gap*.84,-.30,.64)
    # Distribute the opening between both lips without pushing the mandible.
    # Full influence at the seam, a rounded falloff toward the mouth corners.
    width=max(1.,float(abs(v[_LIPS[0][0],0])))
    w=np.maximum(0.,1-(abs(v[:,0])/width)**2)**1.45
    result=np.zeros_like(v)
    for indices,blend in zip(_LIPS,(.54,-.46)):
        support=_band(graph,indices,1.92)
        result[:,1]+=amount*blend*support*w
    return result


def _eye(h,graph,v,center,side,gap):
    upper,lower=_LIDS[side]
    axis=v[upper[-1],0]-v[upper[0],0]
    param=(v[:,0]-v[upper[0],0])/axis
    w=np.clip(4.*param*(1.-param),0.,1.)**1.5
    amount=np.clip(gap*.81,-.242,.216)
    d=np.zeros_like(v)
    d[:,1]=amount*w*(.64*_band(graph,upper[2:-2],1.36)-.36*_band(graph,lower[2:-2],1.21))
    radial=v-center
    d[:,2]=-np.clip((radial[:,2]-.24)/.72,0.,1.)*(2*radial[:,1]+d[:,1])*d[:,1]/(2*np.maximum(.75,radial[:,2]))
    return d


def estimate(h,beta,view,row):
    """Measure relative openings only. A translated whole face needs no action."""
    if (row.get("status")!="ok" or row.get("source") not in ("detector","detector_window")
            or abs(pose_yaw(view))>46):
        return None
    v=h.deform(beta,view["expression"])
    p=h.anchors(v)
    target=np.asarray(row["xy"],float)
    if target.shape!=(478,2):
        return None
    pred=np.zeros_like(target)
    pred[h.ids]=project(p,view["K"],view["R"],view["t"])
    active=(np.asarray(row["weights"])>0) & np.isfinite(target).all(1)
    active &= np.isin(np.arange(len(active)),view.get("used_ids",()))
    # Estimate the image scale of a vertical centimetre at the central face.
    shift=project(p+[0.,1.,0.],view["K"],view["R"],view["t"])-pred[h.ids]
    scale=float(np.median(np.linalg.norm(shift,axis=1)))
    if scale<8.:
        return None
    diff=lambda c,a,b,eye: _difference(target,pred,scale,active,c,a,b,eye)
    lips=diff((61,291),(13,),(14,),False)
    right=diff((33,133),(160,159,158),(144,145,153),True)
    left=diff((362,263),(387,386,385),(373,374,380),True)
    rise=_smile(target,pred,scale,active,view)
    if not (lips or right or left or rise):
        return None
    a,b=h.F.ravel(),np.roll(h.F,-1,axis=1).ravel()
    g=csr_matrix((np.linalg.norm(v[a]-v[b],axis=1),(a,b)),shape=(len(v),len(v)))
    fields={}
    if lips:
        fields["lips"]=_mouth(h,g,v,lips)
    if rise:
        fields["corners"]=_corners(h,g,v,rise)
    eyes=np.zeros_like(v)
    for i,gap in enumerate((right,left)):
        if gap:
            eyes+=_eye(h,g,v,h.eye_centers(beta)[i],i,gap)
    if np.any(eyes):
        fields["eyes"]=eyes
    total=np.zeros_like(v)
    used=[]
    for name,field in fields.items():
        for strength in (1.,.72,.48,.28):
            part=field*strength
            part[np.linalg.norm(part,axis=1)<1.e-5]=0.
            if np.linalg.norm(part,axis=1).max()<.015:
                break
            if safe_step(h,beta,total+part,[view["expression"]]):
                total+=part
                used.append(name)
                break
    if not used:
        return None
    ids=np.where(np.any(total!=0.,axis=1))[0]
    return dict(schema="view-1",topology=h.fingerprint,areas=used,indices=ids.tolist(),
                offsets=total[ids].tolist())
