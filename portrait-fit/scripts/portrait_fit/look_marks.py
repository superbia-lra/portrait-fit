"""Sparse, optional, same-frame tracing guides. These never feed the fit."""
import cv2
import numpy as np

from .camera import project
from .surface import contour_contacts, visible

LINES = (
    (33,161,160,159,158,157,133,154,153,145,144,163,33),
    (263,388,387,386,385,384,362,381,380,374,373,390,263),
    (61,40,39,37,0,267,269,270,291,314,17,84,61),
    (78,13,308,14,78),
    (129,98,97,2,326,327,358),
    (234,93,132,58,172,136,150,149,176,148,152,377,400,378,379,365,397,288,361,323,454),
)


def _segments(line, valid, xy):
    """An occluded middle point must not be bridged by a visible line."""
    part=[]
    for i in line:
        if valid(i):
            part.append(xy(i))
        else:
            if len(part)>1:
                yield part
            part=[]
    if len(part)>1:
        yield part


def _normalized(xy, crop):
    return (np.asarray(xy)+.5-crop[:2])/crop[2]


def hair_trace(sam, crop):
    if sam.masks is None:
        return []
    mask=(sam.masks[...,1]>.55).astype("uint8")
    contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    traces=[]
    for loop in sorted(contours,key=cv2.contourArea,reverse=True)[:4]:
        if cv2.contourArea(loop)<160:
            continue
        xy=loop.reshape(-1,2).astype(float)
        coords=((xy*[.1,-.1])+[-19.,15.])@sam.axes+sam.origin
        pts=_normalized(coords,crop)
        bound=np.asarray(sam.rgb.shape[1::-1])
        ok=((xy>2)&(xy<np.array(mask.shape[::-1])-3)&
            (coords>sam.scale*.25)&(coords<bound-sam.scale*.25)&(pts>0.)&(pts<1.)).all(axis=1)
        for segment in _segments(range(len(loop)),ok.__getitem__,pts.__getitem__):
            if len(segment)<9:
                continue
            curve=cv2.approxPolyDP(np.asarray(segment,dtype="f"),.0035,False)
            traces.append(np.round(curve.reshape(-1,2).astype(float),4).tolist())
    return traces


def traces(head, pos, view, row, crop):
    k,r,t=[np.asarray(view[key],float) for key in ("K","R","t")]
    orig=np.asarray(row["xy"],float)[head.ids]
    ok=(np.asarray(row["weights"])[head.ids]>0)&np.isfinite(orig).all(1)
    pts=head.anchors(pos)
    a,b,w,hit=contour_contacts(head,pos,k,r,t,np.where(ok[:,None],orig,np.nan))
    pts[hit]=pos[a[hit]]*(1.-w[hit,None])+pos[b[hit]]*w[hit,None]
    ok &= np.where(head.roles=="outline",hit,visible(head,pos,k,r,t))
    model=project(pts,k,r,t)
    for x in (orig,model):
        ok &= ((x>=-.5)&(x<[row["width"]-.5,row["height"]-.5])).all(1)
    both=np.stack((_normalized(orig,crop),_normalized(model,crop)),axis=1)
    ok &= ((both>0)&(both<1)).all(axis=(1,2))
    pair={int(i):x for i,x in zip(head.ids[ok],both[ok])}
    paths=[]
    for key,line in enumerate(LINES):
        for segment in _segments(line, pair.__contains__, pair.__getitem__):
            paths.append([key,np.round(np.asarray(segment).transpose(1,0,2),5).tolist()])
    # Signed changes in two projected widths, in original photo pixels.
    gaps={}
    for name,ids in (("eye_span",(33,263)), ("mouth_width",(61,291)),("nose_width",(98,327))):
        if all(i in pair for i in ids):
            orig_px,model_px=np.linalg.norm(pair[ids[0]]-pair[ids[1]],axis=-1)*crop[2]
            gaps[name]=[round(float(orig_px),2),round(float(model_px),2)]
    return dict(lines=paths, distances=gaps)


def central_fringe(sample):
    """Lower visible hair across the central forehead in roll-corrected coordinates.

    Reject columns ending at the photo crop or on isolated strands.
    """
    if sample.masks is None:
        return None
    mask=sample.masks[...,1]>.55
    if mask.shape!=(380,380):
        raise ValueError("发缘采样尺寸有误")
    values=[]
    for j in range(173,208):
        rows=np.flatnonzero(mask[40:146,j])+40
        if rows.size<6 or rows[-1]>=140:
            continue
        k=rows[-1]
        if not mask[k-4:k+1,j].all() or mask[k+2:k+6,j].any():
            continue
        pt=np.array([j-190,150-k])*.10@sample.axes+sample.origin
        if (pt<.26*sample.scale).any() or (pt>np.array(sample.rgb.shape[1::-1])-.26*sample.scale).any():
            continue
        values.append((150.-k)*.10)
    if len(values)<24 or np.ptp(np.percentile(values,[10,90]))>1.5:
        return None
    return round(float(np.median(values)),2)


def shared_colors(reference, rendered, source_mask, render_mask):
    """Compare displayed image colours on corresponding, visible sample cells only."""
    if source_mask is None or render_mask is None:
        return {}
    y,x=np.mgrid[0:380,0:380].astype('f')
    x,y=x*.1-19.,15.-y*.1
    skin=(source_mask[...,3]>.72)&(render_mask[...,3]>.72)
    hair=(source_mask[...,1]>.77)&(render_mask[...,1]>.77)
    cheek=skin&(y<-1.35)&(y>-3.12)&(np.abs(x)<4.73)&(np.abs(x)>2.87)
    crown=hair&(y>6.3)&(y<11.84)&(np.abs(x)<6.56)
    values={}
    zones=(("left",cheek&(x<0),91),("right",cheek&(x>0),91),("hair",crown,263))
    for label,mask,minimum in zones:
        # Segmentation supplies support, not a colour. Sample the RGB values from each frame.
        if np.count_nonzero(mask)<minimum:
            continue
        samples=[frame[mask] for frame in (reference,rendered)]
        values[label]=dict(n=int(mask.sum()),rgb=[np.rint(np.median(s,axis=0)).astype(int).tolist()
                                                 for s in samples])
    return values


def rendered_hair(image, row, crop, model, guides, *, reference=None, sampling=None):
    """Apply the same optional segmenter, grid, orientation and threshold to the finished frame."""
    from . import look_sample
    anchor=guides.get("fringe_level")
    if not guides.get("hair") and reference is None:
        return
    origin,axes,scale=look_sample.face_axes(row)
    resolution=image.shape[0]
    factor=resolution/crop[2]
    y,x=np.mgrid[0:380,0:380].astype(np.float32)
    origin=(origin+.5-crop[:2])*factor-.5
    sam=look_sample.Sample(image,None,x*.1-19.,15.-y*.1,origin,axes*factor,None,scale*factor)
    uv=sam.grid().astype("f")
    patch=cv2.remap(image,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(114,114,114))
    sam.masks=look_sample.segment(patch,model)
    if sam.masks is None:return
    sam.masks[~((uv>0)&(uv<resolution-1)).all(axis=-1)]=0.
    if reference is not None:
        guides["swatches"]=shared_colors(reference[0],patch,reference[1],sam.masks)
        if sampling is not None:
            sampling.update(source=reference[0],source_mask=reference[1],render_mask=sam.masks,uv=uv)
    if not guides.get("hair"):
        return
    line=hair_trace(sam,[0.,0.,float(resolution)])
    if not line:return
    guides["render_hair"]=line
    observed=central_fringe(sam)
    if observed is not None and anchor is not None:
        # Positive means higher in the common eye-aligned frame. Report source pixels only.
        guides["fringe_delta_px"]=round(float((observed-anchor)*scale),1)
        guides["fringe_tol_px"]=round(float(.25*scale),1)
