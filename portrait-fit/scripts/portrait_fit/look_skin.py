"""Build a head-space pigment atlas. No input image, iris or mouth cavity enters the scene."""
import numpy as np
import cv2
from scipy.interpolate import RBFInterpolator, PchipInterpolator

from .look_sample import color, smooth, linear
from .detail_guard import _LIDS, _LIPS, _LIP_BORDERS
from .camera import project

SPAN = 20.
BOTTOM = -12.
MOUTH = (61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146)
INNER = (78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95)
EYES = ((33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7),
        (263,466,388,387,386,385,384,398,362,382,381,380,374,373,390,249))
BROWS = ((70,63,105,66,107,55,65,52,53,46),(300,293,334,296,336,285,295,282,283,276))


def mapping(v):
    """Bind to the neutral catalogue cage, even when a snapshot is smiling."""
    v = np.asarray(v)
    uv = (v[:,:2]-[-SPAN/2,BOTTOM])/SPAN
    gate = smooth(v[:,2],2.65,5.7)*smooth(v[:,1],-11.95,-10.5)*smooth(v[:,1],8.,6.2)
    # The nose underside, lip interior and the inside of the eye sockets
    # must not repeat photographic details all the way into the skull.
    return uv, gate


def cavity(vertices):
    """Mask the internal nostril loops on this topology, mirrored across the rest plane."""
    from scipy.spatial import cKDTree
    mask=np.zeros(len(vertices),dtype='f')
    reflection=cKDTree(vertices)
    for falloff, ids in [(.24,[2514,2515,2516,2517,2518,2519,2520,2521,2530,2550]),
                         (.76,[2531,2532,2533,2534,2535,2536,2537,2538,2539,2540,2551]),
                         (1.,list(range(2566,2584)))]:
        dist,mirror=reflection.query(vertices[ids]*[-1.,1.,1.])
        if np.max(dist)>.01:
            raise ValueError("外观头模拓扑不相容")
        mask[ids]=mask[mirror]=falloff
    return mask


def _grid(n):
    t = (np.arange(n,dtype=np.float32)+.5)*SPAN/n
    return np.meshgrid(t-SPAN/2,t+BOTTOM)


def _probe_field(head, sample, positions, v):
    """Use eyes, nose and lip margins as sampling guides only. Never deform the head."""
    base=head.L[:,:2]
    proj=project(head.anchors(positions),v["K"],v["R"],v["t"])
    raw=sample.xy[head.ids]
    keep=(np.abs(base[:,0])<6.9)&(head.L[:,2]>3.2)&(head.roles!="outline")
    ok = np.isfinite(raw).all(1) & (np.linalg.norm(proj-raw,axis=1)<2.25*sample.scale)
    target = np.where(ok[:,None],raw,proj)
    keep &= np.isfinite(target).all(axis=1)
    if keep.sum()<20:
        raise ValueError("可用的表面采样位置不足")
    # Evaluate a smooth low-density chart first. Avoid a dense pixel-by-landmark matrix.
    x,y=_grid(160)
    points=np.stack((x,y),axis=-1)
    guide=RBFInterpolator(base[keep],target[keep],smoothing=.045)
    plain=guide(points.reshape(-1,2)).reshape(160,160,2)
    return plain.astype(np.float32)


def _poly(side, uv, indices):
    points=uv[list(indices)]
    m=np.zeros((side,side),np.uint8)
    if np.isfinite(points).all():
        cv2.fillPoly(m,[np.rint(np.clip(points,-side,2*side)).astype('i')],1)
    return m


def _blur(a,sigma):
    if sigma<=.15:return a
    # A reduced grid keeps large variations independent of output texture density.
    if sigma>4.5:
        h,w=a.shape[:2]
        k=max(2,int(sigma/2.4))
        low=cv2.resize(a,(max(2,w//k),max(2,h//k)),interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(low,(0,0),sigma/k),(w,h))
    return cv2.GaussianBlur(a,(0,0),sigma)


def _line(vertices, row, x):
    pts = vertices[row,:2]
    u,idx=np.unique(pts[:,0],return_index=True)
    return PchipInterpolator(u,pts[idx,1])(np.clip(x,u[0],u[-1])).astype('f')


def _mouth(sample):
    p=sample.xy[list(MOUTH)]
    if not np.isfinite(p).all():
        return None
    mid=(p.min(0)+p.max(0))*.5
    width=max(1.,np.linalg.norm(p[0]-p[10]))
    if width<34:return None
    scale=180./width
    uv=(sample.xy-mid)*scale+128.
    tex=np.stack(np.meshgrid(np.arange(256),np.arange(256)),axis=-1)
    at=((tex-128.)/scale+mid).astype("f")
    samples=cv2.remap(sample.rgb,at,None,cv2.INTER_LINEAR)
    area=_poly(256,uv,MOUTH)
    area[_poly(256,uv,INNER).astype(bool)]=0
    ok = cv2.erode(area,np.ones((5,5),np.uint8))>0
    ok &= (sample.confidence(at,3)>.36)&(samples[...,0]>42)
    if ok.sum()<120:return None
    col = np.median(samples[ok],axis=0)
    if col[0]<1.045*col[1] or col[0]<.9*col[2]:return None
    return col


def lip_span(sample, positions, view):
    """Constrain the coloured band, never move the fitted lip edge or the oral opening."""
    xy=sample.xy
    across=xy[291]-xy[61]
    width=np.linalg.norm(across)
    if not np.isfinite(width) or width<42 or abs(view.get('yaw',0))>34:
        return [1.,1.]
    down=across[::-1]*[-1.,1.]/width
    screen=project(positions,view["K"],view["R"],view["t"])
    spans=[]
    for a,b,pair in zip(_LIPS,_LIP_BORDERS,((13,0),(17,14))):
        observed=(xy[pair[0]]-xy[pair[1]])@down
        expected=abs((screen[a[len(a)//2]]-screen[b[len(b)//2]])@down)
        if np.isfinite(observed) and .024*width<observed<.29*width and expected>2:
            spans.append(float(np.clip(1.+.76*(observed/expected-1.),.78,1.09)))
        else:
            spans.append(1.)
    return spans


def _skin_points(gray,mask,x,y,unit,scale):
    """Small isolated high-contrast sites only. Reject long edges, makeup and low resolution."""
    out=np.zeros_like(gray)
    if scale<15:return out,0
    valid=(mask>.36)&(np.abs(x)>1.92)&(np.abs(x)<5.5)&(y<-1.04)&(y>-5.67)
    signal=_blur(gray,unit*.117)-_blur(gray,unit*.024)
    cut=valid&(signal>np.maximum(gray*.094,17.))
    _,labels,stats,_=cv2.connectedComponentsWithStats(cut.astype('uint8'),8)
    hits=0
    for i,(a,b,w,h,area) in enumerate(stats[1:],start=1):
        if (not .0013*unit**2<area<.049*unit**2 or
                min(w,h)<2 or max(w,h)>unit*.27 or max(w,h)>min(w,h)*1.8 or area<.48*w*h):
            continue
        box=np.s_[b:b+h,a:a+w]
        at=labels[box]==i
        strength=signal[box][at]
        if float(strength.max())>28. and hits<36:
            out[box][at]=np.clip((strength-12.)/87.,.04,.48)
            hits+=1
    return _blur(out,max(.6,unit*.025)),hits


def _lid_fields(base,x,y):
    # Eyeliner, the lid margin and the faint tear trough stay attached to the skin.
    span=np.zeros_like(x)
    liner=np.zeros_like(x)
    soft=np.zeros_like(x)
    for top,bottom in _LIDS:
        u=base[top,0]
        v=smooth(x,u.min()-.23,u.min()+.16)*smooth(x,u.max()+.23,u.max()-.16)
        t=_line(base,top,x[0])[None,:]
        b=_line(base,bottom,x[0])[None,:]
        up=y-t
        down=b-y
        hide=v*smooth(up,.41,.08)*smooth(down,.41,.08)
        span=np.maximum(span,hide)
        liner+=v*(.87*np.exp(-np.square((up-.048)/.102))+
                  .31*np.exp(-np.square((down-.018)/.079))+
                  .24*np.exp(-np.square((up-.35)/.078)))
        soft+=v*(.20*np.exp(-np.square((up-.39)/.48))+
                 .085*np.exp(-np.square((down-.33)/.33)))
    return span,liner,soft


def relief(gray, mask, x, y, unit, scale, yaw):
    """Estimate a bounded signed microcontrast signal. Mask unreliable side or low-res views."""
    gain=float(smooth(scale,12.,24.)*smooth(abs(yaw),31.,14.))
    if gain<=0.:
        return np.zeros_like(gray)
    side=np.abs(x)
    # Resolve lines that survive slight smoothing, not the full photographic shading.
    fine=_blur(gray,max(.63,unit*.021))
    wide=_blur(fine,unit*.128)
    d=(fine-wide)/np.maximum(wide,62.)
    # Fibres in front of the face are usually near vertical. Require predominantly horizontal
    # creases around the eye and forehead, but allow diagonal folds along the mouth.
    dx=cv2.Sobel(fine,cv2.CV_32F,1,0)
    dy=cv2.Sobel(fine,cv2.CV_32F,0,1)
    xx,yy=[_blur(v*v,unit*.105) for v in (dx,dy)]
    support=(yy+.6)/(xx+yy+1.2)
    lateral=smooth(side,1.45,2.0)*smooth(side,6.68,6.08)
    eyes=lateral*smooth(y,1.95,.6)*smooth(y,-2.69,-1.06)
    brow=smooth(y,2.03,2.75)*smooth(y,6.23,4.95)*smooth(side,5.16,3.67)
    fold=smooth(y,-2.69,-3.74)*smooth(y,-9.43,-7.03)
    fold*=np.exp(-np.square((side-1.81+.32*(y+3.81))/1.14))
    cheek=lateral*smooth(y,-.93,-1.87)*smooth(y,-6.87,-3.84)
    region=np.maximum.reduce([eyes*1.34,brow,.90*fold,.52*cheek])
    orient=np.maximum(smooth(support,.12,.51),fold*.81+.13)
    good=smooth(wide,38.,80.)*smooth(wide,254.,230.)
    # Keep large discontinuities and colour makeup edges out of this relief layer.
    trust=np.minimum(mask,_blur(mask,unit*.064))*good
    trust*=smooth(_blur(np.abs(d),unit*.080),.18,.068)
    signed=np.clip(d,-.24,.14)*smooth(np.abs(d),.007,.037)
    return np.clip(2.86*signed*trust*orient*region*gain,-.46,.38).astype("f")


def pigment(head,positions,v,sample,values,size=1024):
    """Estimate skin chroma and attenuated local contrast, without copying scene lighting."""
    if not 192<=size<=2048:raise ValueError("外观图集尺寸超限")
    x,y=_grid(size)
    unit=size/SPAN
    scale=sample.scale
    uv=cv2.resize(_probe_field(head,sample,positions,v),(size,size),interpolation=cv2.INTER_CUBIC)
    raw=cv2.remap(sample.rgb,uv,None,cv2.INTER_LINEAR).astype('f')
    fx=np.abs(x)
    h,w=sample.rgb.shape[:2]
    valid=((uv[...,0]>=1)&(uv[...,0]<w-1)&(uv[...,1]>=1)&(uv[...,1]<h-1))
    # Geometry weights and Face Skin exclude most occluders and background contamination.
    skin_conf=sample.confidence(uv,3)
    mask=valid*smooth(skin_conf,.34,.81)*smooth(fx,6.7,5.55)*smooth(y,-11.1,-9.55)*smooth(y,6.5,4.4)
    mask*=smooth(np.square(fx/6.9)+np.square(np.minimum(y+3.,0.)/9.),1.06,.77)
    eye_mask,liner,lid=_lid_fields(head.V,x,y)
    top=_line(head.V,_LIP_BORDERS[0],x[0])[None,:]
    bottom=_line(head.V,_LIP_BORDERS[1],x[0])[None,:]
    mid=(_line(head.V,_LIPS[0],x[0])+_line(head.V,_LIPS[1],x[0]))[None,:]*.5
    # Smooth lip contour and taper the two corners.
    taper=smooth(fx,2.45,1.62)
    cap=lip_span(sample,positions,v)
    top=mid+(top-mid)*(.30+.66*taper)*cap[0]
    bottom=mid+(bottom-mid)*(.24+.67*taper)*cap[1]
    lip=smooth(top-y,-.065,.105)*smooth(y-bottom,-.065,.13)*smooth(fx,2.54,2.08)
    mouth=smooth(y-top,.34,.02)*smooth(bottom-y,.34,.02)*smooth(fx,2.85,2.37)
    gray=raw @ np.array([.299,.587,.114],dtype='f')
    base=np.asarray(values['face'],np.float32)
    lum=float(base@[.299,.587,.114])
    if values['skin_n']<64 or not 28<lum<252:
        raise ValueError("有效肤色样本不足，请改选清晰且光线均匀的外观参考")
    # Do not stamp photographic eyes, eyelashes, teeth or brows into the albedo.
    brow=np.zeros_like(x)
    for ids in BROWS:
        outline=sample.xy[list(ids)]
        if not np.isfinite(outline).all():continue
        box=((uv[...,0]>=outline[:,0].min()-.19*scale)&(uv[...,0]<=outline[:,0].max()+.19*scale)&
             (uv[...,1]>=outline[:,1].min()-.24*scale)&(uv[...,1]<=outline[:,1].max()+.20*scale))
        brow=np.maximum(brow,_blur(box.astype("f"),.09*unit))
    # Separate fine creases from pigment. A narrow band around photo landmarks rejects
    # lids, lashes and cosmetics, even when the neutral cage differs from the photo.
    clear=np.maximum.reduce([mouth,brow,eye_mask])
    for ids in EYES:
        points=sample.xy[list(ids)]
        if not np.isfinite(points).all():continue
        box=((uv[...,0]>=points[:,0].min()-.052*scale)&(uv[...,0]<=points[:,0].max()+.052*scale)&
             (uv[...,1]>=points[:,1].min()-.056*scale)&(uv[...,1]<=points[:,1].max()+.052*scale))
        clear=np.maximum(clear,_blur(box.astype("f"),.045*unit))
    safe=mask*(1.-clear)*smooth(gray,lum*.37,lum*.61)
    safe*=smooth(np.max(np.abs((raw-base)-(gray-lum)[...,None]),axis=-1),52.,25.)
    if sample.masks is None:
        safe*=smooth(fx,5.6,4.1)*smooth(y,4.6,2.71)
    folds=relief(gray,safe,x,y,unit,scale,v.get("yaw",0.))
    # Dilate isolated hair-width dark events so that even their lighter edges
    # are not left as grooves in the forehead or the cheeks.
    small=_blur(gray,unit*.123)
    strand=(small-gray>np.maximum(8.,.061*small))&((fx>3.39)|(y>1.76))
    k=max(3,int(unit*.22)|1)
    reject=cv2.dilate(strand.astype('f'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    reject=_blur(reject,unit*.067)
    mask*=1.-np.maximum.reduce([brow,mouth,eye_mask,reject])
    mask*=smooth(gray,lum*.34,lum*.66)
    mask*=1.-.62*smooth(y,2.65,3.56)*smooth(lum,160.,220.)
    # The inner nose shadow and high-contrast cosmetic edges cannot be transported
    # as pigment. Fade those regions before estimating the low-frequency field.
    edge=np.abs(gray-small)
    extreme=_blur(smooth(edge,10.,32.),unit*.15)
    nose_edge=smooth(fx,2.19,1.56)*smooth(y,-5.62,-4.68)*smooth(y,-2.88,-3.89)
    crease=np.exp(-np.square((fx-1.51+.41*(y+4.13))/.48)-np.square((y+5.13)/1.89))
    bright=smooth(lum,151.,205.)
    mask*=1.-np.clip(.64*extreme+.56*bright*nose_edge+.32*bright*crease,0.,.96)
    mask*=1.-.59*bright*smooth(fx,2.97,4.35)
    mask*=smooth(np.max(np.abs((raw-base)-(gray-lum)[...,None]),axis=-1),64.,32.)
    if sample.masks is None:
        mask*=smooth(fx,6.25,4.8)*smooth(y,4.9,3.1)
    # Feather all rejection bands before adding measured pigment.
    mask=np.minimum(mask+.065,_blur(mask,unit*.087))*valid
    marks,sites=_skin_points(gray,mask,x,y,unit,scale)
    # Wide illumination, mid-scale colour and fine surface signals are independent.
    low=_blur((raw-base)*mask[...,None],unit*1.48)/(_blur(mask,unit*1.48)[...,None]+.07)
    diff=raw-base
    band=diff-low
    luma=band @ np.array([.299,.587,.114],np.float32)
    local=band-luma[...,None]
    high=gray-_blur(gray,max(1.,unit*.083))
    tone=np.clip(.36*luma+.33*high,-33.,24.)
    tone*=1.-.48*bright*smooth(abs(luma),23.,64.)
    residual=(tone[...,None]+np.clip(local,-20,17)*.64+np.clip(low,-32.,32.)*.19)
    # Limit abrupt high-contrast transfers such as eye shadow, flyaways or brows.
    residual=np.clip(residual, -30., 24.)
    gain=smooth(scale,3.,21.)
    offset=mask[...,None]*residual*gain
    # Retain fine photographic detail on low-contrast skin, soften sharp cast shadows.
    bw=np.maximum(extreme,bright*np.maximum(nose_edge,crease))
    blur=_blur(offset,unit*.094)
    addon=(bright*.33+.63*bw).clip(0.,.9)[...,None]
    shade=base+(1.-addon)*offset+addon*blur
    # Restore gentle warm variation around the cheek, earward side and nose.
    cheek=np.exp(-np.square((fx-3.7)/2.0)-np.square((y+2.35)/1.5))
    nose=np.exp(-np.square(x/1.02)-np.square((y+3.55)/.87))
    warm=float(smooth(lum,154.,218.))
    shade+=((cheek+.58*nose)[...,None]*np.array([6.5,-4.8,-3.5],dtype='f'))
    shade+=warm*np.array([3.2,-4.,-6.4],dtype="f")
    shade*=1.-marks[...,None]*np.array([.79,.91,.94],dtype="f")
    shade*=(1.-lid*.82)[...,None]
    # Lip pigment is a measurement, not an image of the photographed mouth.
    mu=_mouth(sample)
    fallback=(base*np.array([.92,.66,.695]))
    measured=mu is not None
    mu=(mu*.86+.14*fallback) if measured else fallback
    mu=np.clip(mu,[30.,14.,12.],255.)
    var=(np.cos(44.*x+2.9*np.sin(x*24.)+2.4*(y-mid))*np.sin(23.*x-2.*y))
    # Vermilion relief is synthetic, oriented along the local curvature of the lip.
    path=x*(1.+.069*(y-mid))+.011*np.sin(24.*y+7.*x)+.022*np.sin(13.*x)
    ridges=np.cos(49.*path+1.06*np.sin(22.*x+1.4*(y-mid)))
    detail=.62*ridges+.38*var
    shape=1.-.043*smooth(y-mid,-.06,.19)+.034*detail+.057*smooth(mid-y,.08,.54)
    lip_rgb=mu[None,None,:]*shape[...,None]
    feather=_blur(lip,unit*.05)
    lip=.50*lip+.50*feather
    # Fade pigment into the lip border without changing the lip opening.
    inside=smooth((top-y)*(y-bottom),.006,.41)
    lip*=.73+.27*inside
    shade=shade+(lip_rgb-shade)*lip[...,None]
    shade=shade*(1.-np.minimum(.68*liner,.61))[...,None]
    shade*=1.-(.17*lip*np.exp(-np.square((y-mid)/.073)))[...,None]
    # Keep the UV boundary neutral; an independent gate protects ears, neck and occiput.
    exposure=float(np.clip(1.022-(lum-123.)*.0020,.74,1.19))
    rgb=(linear(np.clip(shade,2.,255.))*exposure).astype('f')
    rough=.429-(.186+.059*detail)*lip-.073*nose-.033*cheek-.054*np.exp(-np.square(x/2.86)-np.square((y-2.)/3.7))
    surface=np.clip(folds+.061*detail*lip,-.48,.48)
    data=np.stack((np.clip(rough,.115,.8),lip,.5+surface),axis=2).astype('f')
    desc=dict(skin_linear=(linear(np.clip(base+warm*np.array([3.2,-4.,-6.4]),2.,255.))*exposure).tolist(),lip_srgb=mu.tolist(),lip_observed=bool(measured),
              sample_weight=float(mask.mean()),texels=size,eye_bake=False,relief_area=float((np.abs(folds)>.06).mean()),skin_sites=sites,lip_span=cap)
    if not np.isfinite(rgb).all() or not np.isfinite(data).all():
        raise ValueError("外观采样产生无效数值，请换外观参考")
    return rgb,data,desc
