"""Local measurements for appearance. The segmentation model is optional at runtime."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import accents

from .look_model import MODEL, MODEL_SHA, verify
STYLES = ("auto", "parted", "bob", "fringe", "swept", "tucked", "crop", "coils", "none")


def smooth(x, low, high):
    t = np.clip((x-low)/(high-low), 0., 1.)
    return t*t*(3.-2.*t)


def linear(x):
    s = np.maximum(x, 0.) / 255.
    return np.where(s < .04045, s / 12.92, ((s+.055)/1.055)**2.4)


def color(rgb, default):
    return np.median(rgb, axis=0) if len(rgb) else np.array(default, float)


def load_rgb(row):
    rgb = accents._load(row)
    if rgb is None:
        raise ValueError("取色原件缺失、改变或不可用，请先核对这个版本的原照")
    return rgb


def face_axes(row):
    xy = np.asarray(row["xy"], float)
    if xy.ndim != 2 or xy.shape[0] < 468 or xy.shape[1] != 2:
        raise ValueError("外观估计需要完整的稠密面部观测")
    a, b, c, d = xy[[33, 263, 10, 152]]
    dx, dy = b-a, d-c
    width, height = np.linalg.norm(dx), np.linalg.norm(dy)
    if (not np.isfinite(width+height) or min(width,height) < 16 or
            not .6 < height/width < 4.5 or dx[0]*dy[1] <= dx[1]*dy[0]):
        raise ValueError("外观参考的脸太小或眼角方向不可靠，请换较清晰的一张")
    x = dx / width
    scale = .45*width/9.05 + .55*height/17.1
    return (a+b)*.5, np.stack((x, [x[1], -x[0]]))*scale, scale


@dataclass
class Sample:
    rgb: np.ndarray
    xy: np.ndarray
    x: np.ndarray
    y: np.ndarray
    origin: np.ndarray
    axes: np.ndarray
    masks: np.ndarray | None
    scale: float

    def project(self, xy):
        return (xy-self.origin) @ np.linalg.inv(self.axes)

    def confidence(self, uv, channel):
        if self.masks is None:
            return np.ones(uv.shape[:-1], np.float32)
        grid = self.project(uv)
        return cv2.remap(self.masks[...,channel], ((grid[...,0]+19)*10).astype("f"),
                         ((15-grid[...,1])*10).astype("f"), cv2.INTER_LINEAR)

    def grid(self):
        return np.stack((self.x,self.y),axis=-1) @ self.axes + self.origin


def segment(frame, path):
    if path is None or not Path(path).is_file():
        return None
    data = verify(Path(path).read_bytes())
    import mediapipe as mp
    vision = mp.tasks.vision
    opts = vision.ImageSegmenterOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=data),
                                         output_confidence_masks=True,output_category_mask=False)
    with vision.ImageSegmenter.create_from_options(opts) as task:
        info = task.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame)))
        prob = np.stack([item.numpy_view().reshape(frame.shape[:2]) for item in info.confidence_masks],axis=-1)
    if prob.shape!=(*frame.shape[:2],6) or not np.isfinite(prob).all():
        raise ValueError("人像分割模型未返回六个有效通道")
    return prob


def measure(row, model):
    rgb = load_rgb(row)
    origin, axes, scale = face_axes(row)
    xy = np.asarray(row["xy"],float)
    y,x = np.mgrid[0:380,0:380].astype(np.float32)
    y, x = 15-y*.1, x*.1-19
    sample = Sample(rgb,xy,x,y,origin,axes,None,float(scale))
    grid=sample.grid().astype("f")
    patch=cv2.remap(rgb,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(114,114,114))
    sample.masks=segment(patch,model)
    valid=(grid[...,0]>0)&(grid[...,1]>0)&(grid[...,0]<rgb.shape[1]-1)&(grid[...,1]<rgb.shape[0]-1)
    if sample.masks is not None:
        sample.masks[~valid]=0.
    return sample,patch,valid


def neutral_lights(sample, patch, valid):
    """Look for mixed bright grey and dark patches on short hair. Never use skin brightness."""
    if sample.masks is None:
        return 0.
    x,y=sample.x,sample.y
    zone=valid&(sample.masks[...,1]>.73)
    estimates=[]
    for area in ((y>5.)&(np.abs(x)<6.),(y>1.)&(y<7.)&(np.abs(x)>5.)&(np.abs(x)<9.)):
        rgb=patch[zone&area].astype("f")
        if len(rgb)<70:
            return 0.
        grey=np.ptp(rgb,axis=1)<22.
        lum=rgb@[.299,.587,.114]
        estimates.append(float(((lum>130.)&grey).mean())*float(smooth((lum<102.).mean(),.02,.19)))
    return round(float(np.clip((min(estimates)-.04)*2.15,0.,.42)),4)


def profile(sample, patch, valid):
    x,y = sample.x,sample.y
    skin_zone = valid & (np.abs(x)<5) & (((y<-.85)&(y>-4.3)&(np.abs(x)>2.))|((y>2.3)&(y<4.7)&(np.abs(x)<3.)))
    top_zone = (y>6)&(y<10.7)&(np.abs(x)<5.)
    if sample.masks is not None:
        skin = skin_zone & (sample.masks[...,3]>.66)
        hconf = sample.masks[...,1]
    else:
        skin = skin_zone
        # A color-only hint for machines without the local optional weights.
        shade = np.median(patch[skin]) if skin.any() else 168.
        hconf = (.7*(patch.mean(2)<min(108,shade*.65))).astype("f")
    face_rgb = color(patch[skin], [189.,139.,112.])
    hair = (hconf>.58) & valid & ((np.abs(x)/11.5)**2+((y-2)/13)**2<1.55)
    hair_sample = hair & (top_zone | ((np.abs(x)>6.) & (y>-5.) & (y<8.)))
    tints=patch[hair_sample]
    rgb = color(tints, [64.,48.,40.])
    def area(a, b):
        return float(np.count_nonzero((hconf>.52)&valid&(np.abs(x)>5.)&(np.abs(x)<13.)&(y>a)&(y<=b))*.01)
    def row_height(col):
        z=hair & (np.abs(x-col)<.16) & (y>1.) & (y<10.5)
        return round(float(np.quantile(y[z],.05)),2) if z.any() else None
    line = [row_height(i) for i in range(-6,7)]
    heights=[v for v in line[3:10] if v is not None]
    hairline=float(np.median(heights)) if heights else 6.25
    style_hint = dict(lower=area(-20,-13),chin=area(-13,-8),ears=area(-8,-2),
                      sides=area(-2,4),top=int(np.count_nonzero(top_zone&hair))*.01,
                      fringe=area(2.,4.),line=line,hairline=round(hairline,2),
                      crown=round(float(y[hair&(np.abs(x)<6)].max()),2) if np.any(hair&(np.abs(x)<6)) else None,
                      side_visible=round(float(valid[(y<-12)&(np.abs(x)<11)].mean()),3),
                      top_visible=round(float(valid[top_zone].mean()),3))
    return dict(face=face_rgb.tolist(), hair=rgb.tolist(), scale=sample.scale,
                neutral_lights=neutral_lights(sample,patch,valid), hair_n=len(tints), skin_n=int(skin.sum()), segmented=sample.masks is not None,
                features=style_hint)


def choose_hair(stats,style="auto",part=None):
    if style not in STYLES:raise ValueError("未知发型")
    f=stats["features"]
    lower=f["lower"]
    ears=f["ears"]
    if style=="auto":
        if (stats['hair_n']<250 and f['top_visible']>.5) or stats['hair_n']<115:
            style="none"
        elif f["hairline"]<4.65 and ears>16:
            style="fringe"
        elif lower>=22 and ears>=12:
            style="parted"
        elif f["chin"]>=13 and ears>=14:
            style="tucked" if f["hairline"]>8.4 else "bob"
        elif f["sides"]<18 and f["crown"] is not None and f["crown"]<12.3:
            style="coils" if f["top"]>21 else "crop"
        elif f["top"]<8.:
            style="crop"
        else:
            style="swept"
    line=np.array([v if v is not None else -5. for v in f["line"]])
    centre=line[3:10]
    if part is None:
        weight=np.exp((centre-np.max(centre))*2.)
        part=float(np.clip((np.arange(-3,4)*weight).sum()/weight.sum()*.55,-1.5,1.5))
    if not np.isfinite(part) or abs(part)>3.:
        raise ValueError("发缝偏置应在模型左右 3 厘米内")
    hair_y=float(np.clip(f["hairline"]*.81+.66,5.5,8.4))
    if style in ("coils","crop","swept","tucked") and stats.get("segmented"):
        # Correct the working scalp height for the eye plane and root overhang.
        hair_y=float(np.clip(.965*f["hairline"]-.33,4.9,8.78))
    tint=np.array(stats["hair"],float)
    shade=np.clip(linear(tint)*.57,[.009,.005,.004],[.67,.61,.55])
    if style=='coils':shade=shade*.28
    salt=stats.get('neutral_lights',0.) if style in ('crop','coils','swept') else 0.
    return dict(style=style,part=part,hair_y=hair_y,tint=shade.tolist(),salt=salt)


def scalp(vertices,faces):
    from scipy.spatial import cKDTree
    from .look_strands import ORIGIN,AXES
    from .raster import subdivide
    v,_=subdivide(vertices,faces)
    p=(v-ORIGIN)/AXES
    length=np.linalg.norm(p,axis=1)
    keep=(length>.75)&(length<1.14)&(p[:,1]>-.7)
    tree=cKDTree(p[keep]/length[keep,None])
    a,b=np.meshgrid(np.arange(164)*2*np.pi/164,np.linspace(-np.pi*.5,np.pi*.5,97))
    d=np.stack([np.cos(b)*np.sin(a),np.sin(b),np.cos(b)*np.cos(a)],axis=-1)
    dist,ids=tree.query(d,k=5)
    w=1./np.maximum(.012,dist)**2
    radius=(w*length[keep][ids]).sum(2)/w.sum(2)
    return cv2.GaussianBlur(radius.astype("f"),(5,5),.69)


def hair_edges(sample):
    """Outer silhouette observations in the roll-corrected eye frame, no photo mask retained."""
    if sample.masks is None:return {}
    out={}
    a=sample.masks[...,1]
    for sign,side in ((-1,"left"),(1,"right")):
        edges=[]
        for y in (-16.,-12.,-9.,-6.,-3.,0.,3.,5.,7.,9.,11.):
            col=(15.-y)*10
            m=(a[int(col)-4:int(col)+5].mean(0)>.54)
            r=sign*sample.x[0]
            x=r[m&(r>.1)]
            edges.append([round(float(x.min()),2),round(float(x.max()),2)] if len(x)>4 else None)
        out[side]=edges
    return out


def iris_color(sample):
    """Estimate the iris hue outside the pupil, avoiding whites and corneal highlights."""
    found=[]
    if len(sample.xy)>=478:
        t=np.linspace(-1.,1.,39)
        x,y=np.meshgrid(t,t)
        annulus=(x*x+y*y<.72)&(x*x+y*y>.26)&(abs(y)<.42)
        for i in (468,473):
            p=sample.xy[i:i+5]
            if not np.isfinite(p).all():continue
            r=np.median(np.linalg.norm(p[1:]-p[0],axis=-1))
            if not 5.0<=r<=sample.scale*.96:continue
            coords=(np.stack((x,y),axis=-1)*r+p[0]).astype("f")
            patch=cv2.remap(sample.rgb,coords,None,cv2.INTER_LINEAR)
            obs=patch[annulus]
            lum=np.mean(obs,axis=-1)
            valid=(lum>18)&(lum<145)
            if valid.sum()>18:
                found.append(np.median(obs[valid],axis=0))
    if not found:return [.049,.028,.017],False
    c=np.mean(found,axis=0)
    hue=(c/np.mean(c)).clip(.62,1.56)
    # Recording exposure and cast make absolute iris reflectance ambiguous.
    if float(np.ptp(hue))<.105 and c.mean()<64.:
        hue=np.array([1.23,.96,.72])
    bright=np.clip(.035+.0013*(c.mean()-34.),.031,.142)
    return (.78*bright*hue**1.65).clip(.008,.24).tolist(),True


def brow_sample(head,vertices,neutral,view,row,sample):
    """Lift measured brow bands to rest space for use in every pose."""
    from .appearance import _SIDES,intersect
    from .camera import project
    from scipy.interpolate import PchipInterpolator
    if abs(view.get("yaw",0))>32:return None,None
    ok=np.asarray(row['weights'])>0
    vertices=np.asarray(vertices)
    tri=np.vstack([head.F[:,[0,1,2]],head.F[:,[0,2,3]]])
    pts=project(vertices,view['K'],view['R'],view['t'])
    screen=np.c_[pts,(vertices @ np.array(view['R'])[2]+np.ravel(view['t'])[2])]
    hits={}
    for sign,ids in zip((-1.,1.),_SIDES):
        band=accents._brow_strip(sample.rgb,sample.xy,ok,ids)
        if band is None:continue
        center=.5*(sample.xy[ids[:5]]+sample.xy[ids[5:]])
        across=center[-1]-center[0]
        down=across[::-1]*[-1.,1.]*np.sign(across[0])
        measured=center+down*band[0,:,None]
        pos=intersect(tri,screen,neutral,measured)
        pos[:,0]*=sign
        if (not np.isfinite(pos).all() or np.min(pos[:,2])<3.35 or
                not np.all((pos[:,1]>.5)&(pos[:,1]<4.25)) or
                not np.all(np.diff(pos[:,0])>.03) or not .3<pos[0,0]<3.
                or not 4.0<pos[-1,0]<7.):continue
        span=np.clip(np.linalg.norm(across)/sample.scale*band[1],.20,.81)
        hits[sign]=np.stack([pos[:,0],pos[:,1],span,band[2]])
    if not hits:return None,None
    average=np.mean(list(hits.values()),axis=0)
    u=np.linspace(0,1,49)
    strips=[]
    for sign in [1.,-1.]:
        # Mirror only when one brow is occluded. Dampen observed asymmetry and avoid a
        # spurious kink from a single poor match in the five sampled band centres.
        x,y,width,amount=average+.62*(hits.get(sign,average)-average)
        y=average[1]+np.clip(y-average[1],-.155,.155)
        X=x[0]+(x[-1]-x[0])*u
        mid=PchipInterpolator(x,y)(X)
        thick=PchipInterpolator(x,width)(X)
        thick*=np.interp(u,[0,.1,.48,.76,1.],[.49,.89,.92,.82,.082])
        start=sign*X[:,None]*np.ones((1,5))
        height=mid[:,None]+thick[:,None]*np.linspace(-.5,.5,5)
        strips.append(np.column_stack([start.ravel(),height.ravel()]))
    coords=np.vstack(strips)
    rest=intersect(tri,np.c_[neutral[:,:2],1.e6-neutral[:,2]],neutral,coords)
    if not np.isfinite(rest).all() or rest[:,2].min()<3.3:return None,None
    rest[:,2]+=.028
    return rest,dict(visible_sides=len(hits),density=float(average[3,1:4].mean()),span=float(average[2].mean()))


def brow_pose(head,neutral,posed,guide):
    if guide is None:return None
    from .appearance import intersect
    tri=np.vstack([head.F[:,[0,1,2]],head.F[:,[0,2,3]]])
    shift=intersect(tri,np.c_[neutral[:,:2],1.e6-neutral[:,2]],posed-neutral,guide[:,:2])
    return guide+shift if np.isfinite(shift).all() else None
