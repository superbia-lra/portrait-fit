"""Small, bilateral lower-cheek and mandibular contour correction.

Only near-front views with valid contacts on both sides can change the width.
The dynamic silhouette is recomputed after the proposed deformation.
"""
from collections import Counter
from dataclasses import replace
import numpy as np

from .camera import project
from .detail_guard import safe_step
from .surface import contour_contacts


_PAIRS = ((132,361),(58,288),(172,397),(136,365),(150,379))


def _fields(h):
    x,y,z=h.V.T
    fade=np.clip((abs(x)-2.6)/1.33,0.,1.)*np.clip((z+2.3)/2.2,0.,1.)
    fade*=np.clip((-y-2.65)/1.65,0.,1.)*np.clip((y+10.94)/1.4,0.,1.)
    fade=fade**2*(3-2*fade)
    # A broad cross-section ties the angle of the jaw to the cheek. No
    # vertex moves along the depth or vertical axis, or across the midline.
    fields=[]
    for center,spread in ((-5.,2.35),(-7.65,2.18),(-9.45,1.72)):
        w=np.exp(-.5*((y-center)/spread)**2)
        fields.append(np.sign(x)*fade*w)
    return np.stack(fields,axis=1)


def _contacts(h,beta,row,view,scale,field):
    k,r,t=(np.asarray(view[key],float) for key in ("K","R","t"))
    target=np.asarray(row["xy"],float)[h.ids]
    visible=np.isin(h.ids,view["used_ids"]) & (np.asarray(row["weights"])[h.ids]>0)
    v=h.deform(beta,view["expression"])
    a,c,w,ok=contour_contacts(h,v,k,r,t,np.where(visible[:,None],target,np.nan))
    pt=v[a]*(1-w[:,None])+v[c]*w[:,None]
    uv=project(pt,k,r,t)
    # Pixel derivative of the actual contact under one cm of X motion.
    dx=(project(pt+[.001,0.,0.],k,r,t)-uv)*1000./scale
    motion=(field[a]*(1-w[:,None])+field[c]*w[:,None])
    lookup={int(k):i for i,k in enumerate(h.ids)}
    result={}
    for pair in _PAIRS:
        i,j=(lookup[k] for k in pair)
        if not (ok[i] and ok[j] and visible[i] and visible[j]):
            continue
        axis=uv[j]-uv[i]
        length=np.linalg.norm(axis)
        if length<max(64.,4.5*scale):
            continue
        direction=axis/length
        error=(target[[i,j]]-uv[[i,j]])/scale
        distance=np.linalg.norm(error,axis=1)
        width=.5*(error[1]-error[0])@direction
        coeff=.5*((dx[j]@direction)*motion[j]-(dx[i]@direction)*motion[i])
        result[pair]=dict(width=float(width),coeff=coeff,error=distance)
    return result


def _predict(items):
    count=Counter(g for g,data in items)
    a,b,w=[],[],[]
    for g,data in items:
        for p in data.values():
            a.append(p["coeff"])
            b.append(p["width"])
            w.append(min(1.,.16/max(.01,abs(p["width"])))/len(data)/count[g]/len(count))
    a=np.asarray(a)
    wa=a.T*np.asarray(w)
    return np.linalg.solve(wa@a+.047*np.eye(3),wa@b)


def _consistent(items):
    """Leave each capture group out, or frames if all photos are a single shoot."""
    groups=sorted({g for g,_ in items})
    labels=groups if len(groups)>1 else range(len(items))
    good=0
    folds=min(len(labels),6)
    for n in range(folds):
        banned=set(labels[n::folds])
        train,test=[],[]
        for j,(g,d) in enumerate(items):
            (test if (g if len(groups)>1 else j) in banned else train).append((g,d))
        x=_predict(train)
        progress=[np.mean([abs(v["width"])-abs(v["width"]-v["coeff"]@x) for v in d.values()])
                  for g,d in test]
        good+=int(np.mean(progress)>.004)
    return [good,folds]


def propose(h,rows,beta,views,frames,prior):
    field=_fields(h)
    inputs=[]
    by_id={view["index"]:view for view in views}
    base=replace(h,V=h.V+prior)
    for f in frames:
        if abs(f["yaw"])>20 or f["exp"]["jaw_open"]>.35 or abs(f["exp"]["smile"])>.62:
            continue
        view=by_id[f["index"]]
        row=rows[f["index"]]
        data=_contacts(base,beta,row,view,f["scale"],field)
        # Grossly discrepant contacts are often a hidden cheek or stray hair.
        data={k:v for k,v in data.items() if np.max(v["error"])<.58 and abs(v["width"])<.45}
        if len(data)>=3:
            inputs.append((f["group"],data,row,view,f["scale"]))
    items=[v[:2] for v in inputs]
    record=dict(views=len(items),groups=len({g for g,_ in items}),reason="weak_support",
                depth=False,asymmetry=False)
    zero=np.zeros_like(h.V)
    if len(items)<2:
        return zero,record
    good,folds=record["folds"]=_consistent(items)
    if good<max(2,folds//2+1):
        return zero,dict(record,reason="inconsistent")
    delta=zero.copy()
    delta[:,0]=field@_predict(items)
    peak=np.max(abs(delta[:,0]))
    if peak<.034:
        return zero,dict(record,reason="little_signal")
    delta*=min(.88,.158/peak)
    delta[np.abs(delta)<1.e-5]=0.
    if (np.max(np.linalg.norm(prior+delta,axis=1))>.2 or
            not safe_step(h,beta,prior+delta,[v["expression"] for v in views])):
        return zero,dict(record,reason="geometry")
    after=replace(base,V=base.V+delta)
    before_values,after_values=[],[]
    weights=[]
    counts=Counter(g for g,d in items)
    for group,old,row,view,scale in inputs:
        now=_contacts(after,beta,row,view,scale,field)
        if not old.keys()<=now.keys():
            return zero,dict(record,reason="visibility")
        for key,v in old.items():
            before_values.extend(v["error"])
            after_values.extend(now[key]["error"])
            weights.extend([1./(counts[group]*len(old))]*2)
    a,b=[float(np.average(z,weights=weights)) for z in (before_values,after_values)]
    m,n=[float(np.percentile(z,90)) for z in (before_values,after_values)]
    if b>a-.006 or n>m+.012:
        return zero,dict(record,reason="regression")
    return delta,dict(record,reason="accepted",max_mm=round(float(np.max(abs(delta)))*10,4),
                      score=dict(points=len(before_values),mean_mm=[a*10,b*10],p90_mm=[m*10,n*10]))
