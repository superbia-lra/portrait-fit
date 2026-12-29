"""Optional saved trial of the outer lip border. Never update a project here."""
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .. import detail_guard, evidence, manual, mimic, motion, store, tissue_guard, tissue_sources, workflow
from ..head import load_head

_IDS = (33,263,0,13,14,17,37,267,84,314,61,291)


def field(h):
    # perimeter response on centre of visible lip, inner seam and corners fixed.
    a,b=h.F.ravel(),np.roll(h.F,-1,axis=1).ravel()
    d=np.linalg.norm(h.V[a]-h.V[b],axis=1)
    g=csr_matrix((d,(a,b)),shape=(len(h.V),len(h.V)))
    def attach(mask):
        return h.tri[mask][h.bary[mask]>.000001].tolist()
    locked=sorted(set(attach(~np.isin(h.ids,(0,37,267,39,269,40,270,84,314,17)))+sum(detail_guard._LIPS,[])))
    away=dijkstra(g,indices=locked,min_only=True)
    delta=np.zeros_like(h.V)
    for sign,edge in zip([1,-1],detail_guard._LIP_BORDERS):
        dist=dijkstra(g,indices=edge,min_only=True)
        mask=np.maximum(0.,1.-(abs(h.V[:,0])/2.30)**2)**2
        fade=np.minimum(1.,away/.73)
        delta[:,1]+=sign*np.exp(-(dist/.95)**2)*np.maximum(0.,1-(dist/1.95)**2)**2*mask*fade
    avg=csr_matrix(((1./d)/np.bincount(a,weights=1./d)[a],(a,b)),shape=g.shape)
    moving=abs(delta[:,1])>.0001
    for _ in range(3):
        delta[moving]=(.62*delta+.38*(avg@delta))[moving]
    delta[~moving]=0.
    return delta/abs(delta).max()


def _sizes(points):
    """Two lateral spans check a central outer-rim fit. Do not fit the slit."""
    line=points[263]-points[33]
    span=np.linalg.norm(line)
    if not np.isfinite(span) or span<60.:
        return None
    down=line[::-1]*[-1.,1.]*100./span**2
    upper=(points[13]-points[0])@down
    lower=(points[17]-points[14])@down
    slit=(points[14]-points[13])@down
    side=np.array([(points[low]-points[high])@down for high,low in ((37,84),(267,314))])
    if (min(upper,lower)<1. or max(upper,lower)>28. or np.min(side)<3.
            or slit<-.25 or slit>18. or np.linalg.norm(points[61]-points[291])<38.):
        return None
    return np.r_[upper+lower,side]


def _sample(h,rows,beta,v,mode):
    row=rows[v["index"]]
    g=store.group_id(row)
    if (g=="unknown" or abs(evidence.pose_yaw(v))>25. or
            row.get("source") not in ("detector","detector_window") or
            set(_IDS)&set(v.get("large_residual_ids",())) or
            not {0,13,14,17,61,291}.issubset(v.get("used_ids",[]))):
        return None
    chosen=np.isin(h.ids,_IDS)
    ids=h.ids[chosen]
    xy=np.asarray(row["xy"],float)[ids]
    weights=np.asarray(row["weights"],float)[ids]
    if (len(ids)!=len(_IDS) or not np.all(weights>.1) or not np.isfinite(xy).all()
            or (xy<-.5).any() or (xy>=[row["width"]-.5,row["height"]-.5]).any()):
        return None
    ref=_sizes(dict(zip(ids,xy)))
    if ref is None:
        return None
    model=replace(h,V=h.V+mimic.offset(h,v)+motion.offset(h,v))
    def read(distance):
        uv,visible=evidence.projected(replace(model,V=model.V+mode*distance),row,beta,v)
        if not visible[chosen].all() or not np.isfinite(uv[chosen]).all():
            return None
        return _sizes(dict(zip(ids,uv[chosen])))
    first=read(0.)
    perturbed=read(.02)
    if first is None or perturbed is None:
        return None
    sensitivity=(perturbed[0]-first[0])/.02
    if not 6.<sensitivity<50.:
        return None
    return dict(group=g,index=v["index"],read=read,first=first,ref=ref,
                requested=(ref[0]-first[0])/sensitivity)


def _safe(h,beta,views,delta):
    if not tissue_guard.safe_step(h,beta,delta,[v["expression"] for v in views]):
        return False
    # Test both layer orders so capture can retain the exact expression keys.
    trial=replace(h,V=h.V+delta)
    for v in views:
        expr=[v["expression"]]
        pose=mimic.offset(h,v)
        move=motion.offset(h,v)
        if (np.any(pose) and not detail_guard.safe_step(trial,beta,pose,expr)):
            return False
        if (np.any(move) and not tissue_guard.safe_step(replace(trial,V=trial.V+pose),beta,move,expr)):
            return False
        if (np.any(pose) or np.any(move)) and not tissue_guard.safe_step(
                replace(h,V=h.V+pose+move),beta,delta,expr):
            return False
    return True


def _trial(samples,groups,amount):
    records=[]
    for sample in samples:
        updated=sample["read"](amount)
        if updated is None:
            return None
        old=abs(sample["first"]-sample["ref"])
        new=abs(updated-sample["ref"])
        if new[0]>=old[0]:
            return None
        records.append(dict(id="P%02d"%(sample["index"]+1),group=groups.index(sample["group"])+1,
                            before_error=float(old[0]),after_error=float(new[0]),
                            sides_before=old[1:].tolist(),sides_after=new[1:].tolist()))
    # Both lateral spans must be preserved or improve in each event.
    for i in range(len(groups)):
        change=[np.subtract(v["sides_after"],v["sides_before"]) for v in records if v["group"]==i+1]
        if np.max(np.mean(change,axis=0))>1.e-6:
            return None
    return records


def propose(h,rows,beta,views,skipped=()):
    """h is the actual fitted surface with all existing neutral offsets."""
    mode=field(load_head())
    keep,_=tissue_sources.select(rows,views)
    samples=[s for v in keep if v["index"] not in skipped and
             (s:=_sample(h,rows,beta,v,mode)) is not None]
    groups=list(dict.fromkeys(s["group"] for s in samples))
    summary=dict(applied=False,views=len(samples),groups=len(groups))
    if len(samples)<3 or len(groups)<2:
        return dict(summary,reason="insufficient"),None
    signals=np.array([s["ref"][0]-s["first"][0] for s in samples])
    if not (np.all(signals>.8) or np.all(signals<-.8)):
        return dict(summary,reason="inconsistent"),None
    amounts=[np.median([s["requested"] for s in samples if s["group"]==g]) for g in groups]
    # Each group limits the amplitude independently. Stay below the smallest
    # consistent group's estimate. Do not compensate for an extreme single shot.
    step=float(np.sign(signals[0])*min(.085,.68*np.min(np.abs(amounts))))
    for factor in (1.,.70,.45):
        amount=step*factor
        if abs(amount)<.015:
            continue
        values=_trial(samples,groups,amount)
        d=mode*amount
        if values and _safe(h,beta,views,d):
            return dict(summary,applied=True,reason="proposed",coefficient_cm=amount,
                        peak_mm=abs(amount)*10,values=values,vertices=int(np.any(d!=0.,axis=1).sum())),d
    return dict(summary,reason="guard"),None


def study(folder):
    s=store.load(folder/"solution.json")
    if (s["method"]!="joint" or not s.get("converged") or "tissue" not in s
            or store.load(folder/"scene-data/scene.json").get("locked_regions")):
        return dict(applied=False,reason="unsupported"),None
    h=load_head()
    beta=workflow._load_beta(folder,h)
    current=manual.overlay(h,s)
    rows=[{k:v for k,v in r.items() if k!="path"} for r in store.load(folder/"observations.json")]
    return propose(current,rows,beta,s["views"],set(map(int,s["tissue"]["skipped"])))


def save_trial(folder,out,blender,delta):
    """Work from a factory-startup, script-disabled copy. Check the saved key once."""
    source=folder/"head.blend"
    digest=store.digest(source)
    if store.load(folder/"reopen.json")["blend_sha256"]!=digest:
        raise ValueError("模型文件与重开证明不符")
    target=out/"lip-study.blend"
    if target.exists():
        raise FileExistsError(str(target))
    with tempfile.TemporaryDirectory(prefix="pf-lip-") as tmp:
        path=Path(tmp)/"offset.npy"
        np.save(path,delta,allow_pickle=False)
        script=Path(__file__).with_name("preview.py")
        temp=Path(tmp)/"trial.blend"
        cmd=[str(blender),"--background","--factory-startup","--disable-autoexec","--python-exit-code",
             "1","--python",str(script),"--",str(source),str(path),str(temp),digest]
        code=subprocess.run(cmd,capture_output=True,timeout=180.).returncode
        if code or not temp.is_file():
            raise ValueError("不能生成独立唇缘试调文件")
        observed,adjust=manual.extract(folder,temp,blender,timeout=180.)
        if (np.any(adjust) or not np.allclose(observed,delta,atol=2.e-6,rtol=0.) or
                store.digest(source)!=digest or store.version(folder.parent.parent,folder.name)!=folder):
            raise ValueError("唇缘试调或原版已变化")
        with target.open("xb") as fp:
            fp.write(temp.read_bytes())
    return target

