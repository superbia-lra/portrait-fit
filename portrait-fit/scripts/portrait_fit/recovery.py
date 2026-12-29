"""Optional small-face retry for new projects only. No image gets written or resized."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from .image_io import decode_photo
from .observe import MODEL_SHA256, _detector, observe


def consensus(hits, width, height):
    """Demand one stable small box across multiple crop sizes, never choose the largest face."""
    if len(hits)<3 or len({box[2:] for box,_ in hits})<2:
        return None
    data=np.array([value for _,value in hits],float)
    if not np.isfinite(data).all() or np.any(data[:,2:]<36):
        return None
    center=np.median(data,axis=0)
    if (np.any(data[:,2:]/[width,height]>.26)
            or np.any(abs(data[:,:2]-center[:2])/center[2:]>.14)
            or np.any(abs(data[:,2:]/center[2:]-1.)>.22)):
        return None
    # Pick a real detection near the consensus. No averaging or filling of invisible points.
    dev=np.linalg.norm((data-center)/np.tile(center[2:],2),axis=1)
    return hits[int(np.argmin(dev))][0]


def locate(rgb, detect):
    h,w=rgb.shape[:2]
    hits=[]
    for scale,horizontal,vertical in (
            (.55,(0.,.225,.45),(0.,.10,.225,.45)),
            (.40,(0.,.2,.3,.4,.6),(0.,.12,.3,.5,.6))):
        cw,ch=round(w*scale),round(h*scale)
        for u in horizontal:
            for v in vertical:
                x,y=min(w-cw,round(w*u)),min(h-ch,round(h*v))
                faces=detect(rgb[y:y+ch,x:x+cw])
                if len(faces)>1:
                    return None,"multiple_faces"
                if not faces:
                    continue
                pts=np.array([(p.x,p.y) for p in faces[0]],float)
                if pts.shape!=(478,2) or not np.isfinite(pts).all():
                    return None,"no_face"
                pts=pts*[cw,ch]+[x-.5,y-.5]
                lo,hi=pts.min(axis=0),pts.max(axis=0)
                hits.append(((x,y,cw,ch),np.r_[(lo+hi)/2,hi-lo]))
    box=consensus(hits,w,h)
    if box is None:
        if len(hits)>1:
            data=np.array([p for _,p in hits])
            if np.any(np.ptp(data[:,:2],axis=0)>.65*np.median(data[:,2:],axis=0)):
                return None,"multiple_faces"
        return None,"no_face"
    return box,"stable"


def retry(rows, model):
    """Return fresh rows. The ordinary measurement path maps the box to the uncropped frame."""
    def eligible(r):
        opt=r.get("option") or {}
        w,h=r.get("width"),r.get("height")
        return (r.get("status")=="skip" and r.get("reason")=="no_face" and w and h and
                min(w,h)>=240 and opt.get("roi")==[0,0,w,h] and not opt.get("sparse") and
                not opt.get("corrections") and not opt.get("exclude") and
                r.get("pixel_hash") and r["pixel_hash"] not in seen)
    output=list(rows)
    seen={r.get("pixel_hash") for r in rows if r.get("status")=="ok"}
    if not any(eligible(r) for r in rows):
        return output
    blob=Path(model).read_bytes()
    if sha256(blob).hexdigest()!=MODEL_SHA256:
        raise ValueError("face_landmarker.task SHA-256 mismatch")
    with _detector(blob) as detect:
        for i,row in enumerate(rows):
            if not eligible(row):
                continue
            path=Path(row["path"]).resolve()
            opt=dict(row["option"])
            try:
                buf=path.read_bytes()
                if sha256(buf).hexdigest()!=row["sha256"]:
                    continue
                rgb,_=decode_photo(buf,opt)
                box,reason=locate(rgb,detect)
                if box is None:
                    output[i]=dict(row,reason=reason)
                    continue
                x,y,w,h=box
                opt["roi"]=[row["width"]-x-w if opt.get("mirror") else x,y,w,h]
                fresh=observe([path],model,options={path:opt})[0]
                if (fresh.get("sha256")==row["sha256"] and fresh.get("pixel_hash")==row["pixel_hash"]
                        and fresh["status"]=="ok"):
                    output[i]=dict(fresh,source="detector_window")
                    seen.add(row["pixel_hash"])
            except (OSError,ValueError,RuntimeError):
                continue
    return output

