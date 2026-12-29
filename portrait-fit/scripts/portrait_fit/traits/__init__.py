"""Read-only, camera-matched 2-D proportions from a saved fit.

One unit is 1/100 of the distance between projected outer canthi. This is
descriptive in-sample evidence. No evaluation frames or biometric scores.
"""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import evidence, manual, mimic, motion, soft, store, tissue_sources, workflow
from ..head import load_head


# label, measurement, next visual inspection. "Width" is anchor spacing only.
METRICS = {
    "inner": ("内眼角距", "133 ↔ 362", "看内眦位置和眼间距，别把鼻根阴影当眼角。"),
    "eyes": ("双眼开度", "159–145 与 386–374 的均值", "比较上睑弧线和下睑抬高。先排除眯眼和俯仰。"),
    "malar": ("颧前点间距", "50 ↔ 280", "观察颧前转折。该点对位于面内，无法代替颧弓外宽。"),
    "malar_drop": ("颧前相对高度", "168 至 50、280 中点的垂距", "数值越大，颧前在画面中越低。笑时需单看提颊。"),
    "alar": ("鼻翼间距", "98 ↔ 327", "同时看鼻翼外缘与近侧面颊，勿凭高光判断鼻宽。"),
    "lower": ("下颊点间距", "205 ↔ 425", "面内测点不等于外轮廓。查看下颊向口角的过渡。"),
    "cheek_drop": ("下颊相对高度", "168 至 205、425 中点的垂距", "数值越大，下颊在画面中越低。核对鼻翼旁与口角的起伏。"),
    "philtrum": ("鼻底至上唇", "2 至 0 的垂距", "看鼻底和上唇的转折，避免把唇妆当作接缝。"),
    "mouth": ("口角宽度", "61 ↔ 291", "把笑与不笑分开看，检查口角牵动是否过强。"),
    "lip": ("上下唇合计", "0–13 与 14–17 垂距之和", "已扣除唇缝。唇色与检测点会干扰厚薄判断。"),
    "slit": ("中央唇缝", "13 至 14 的垂距", "先核对说话、闭嘴或微笑时的唇缝，只用于当前神态。"),
    "chin": ("下唇至颏底", "17 至 152 的垂距", "察看下唇、颏唇沟和颏垫。张嘴和遮挡会改变距离。"),
}
FIELDS = ("photo", "generic", "base", "fixed", "snapshot")
# Small deltas below this reporting tolerance have no directional label.
# It is not a psychophysical or anatomical threshold.
TOL = .5


def ratios(pts):
    if not {33,263} <= pts.keys():
        return {}
    edge = pts[263]-pts[33]
    scale = np.linalg.norm(edge)
    if not np.isfinite(scale) or scale < 36.:
        return {}
    unit = edge/scale
    down = unit[::-1]*[-1.,1.]
    def width(a,b):
        return abs(float((pts[a]-pts[b])@unit))
    def height(a,b):
        return abs(float((pts[a]-pts[b])@down))
    def below(a,b):
        return float(((pts[a]+pts[b])*.5-pts[168])@down)
    expressions = dict(
        inner=lambda:width(133,362), eyes=lambda:(height(159,145)+height(386,374))*.5,
        malar=lambda:width(50,280), malar_drop=lambda:below(50,280),
        alar=lambda:width(98,327), lower=lambda:width(205,425), cheek_drop=lambda:below(205,425),
        philtrum=lambda:height(2,0), mouth=lambda:width(61,291),
        lip=lambda:height(0,13)+height(14,17), slit=lambda:height(13,14),
        chin=lambda:height(17,152))
    result = {}
    for key,fn in expressions.items():
        try:
            x = 100.*fn()/scale
        except KeyError:
            continue
        if np.isfinite(x):
            result[key]=float(x)
    return result


def compare(values):
    """Compute matched differences within events. A burst gets one vote."""
    known = {v["group"] for v in values if v["group"]!="unknown"}
    use = [v for v in values if not known or v["group"] in known]
    result = dict(known=len(known), used=len(use), mean=None, direction="missing", residual="missing")
    if not use:
        return result
    events = defaultdict(list)
    for v in use:
        events[v["group"]].append([v[key] for key in FIELDS])
    means = np.array([np.mean(photos,axis=0) for photos in events.values()])
    result.update(mean=dict(zip(FIELDS,means.mean(axis=0).tolist())),direction="weak",residual="weak")
    if len(known)<2:
        return result
    photo,generic,_,fixed,snapshot = means.T
    target,model = photo-generic,fixed-generic
    def sign(x):
        return np.where(np.abs(x)<=TOL,0,np.sign(x))
    want,got = sign(target),sign(model)
    if np.all(want==0):
        how="near"
    elif 0 in want or not np.all(want==want[0]):
        how="mixed"
    elif np.all(got==want):
        how="matching"
    elif np.all(got==-want):
        how="opposite"
    elif np.all(got==0):
        how="generic"
    else:
        how="mixed"
    rest=sign(snapshot-photo)
    trend=("high" if np.all(rest>0) else "low" if np.all(rest<0) else
           "near" if np.all(rest==0) else "mixed")
    return dict(result,direction=how,residual=trend)


def analyze(values,key,labels=None):
    if labels is None:
        labels={}
    def label(group):
        if group=="unknown":
            return "未分组"
        return labels.setdefault(group, f"G{len(labels)+1:02d}")
    # Only internal IDs leave this process. Paths and user-entered group
    # names never go in the local table or its vector chart.
    return dict(compare(values),key=key,values=[
        dict(v,group=label(v["group"])) for v in values])


def _one(head, current, beta, tissue, view, row, manual_fit):
    if abs(evidence.pose_yaw(view))>25.:
        return {}, "oblique"
    i = head.ids
    xy = np.asarray(row["xy"],float)[i]
    ok = (np.asarray(row["weights"])[i]>.1) & np.isfinite(xy).all(axis=1)
    ok &= (xy>=-.5).all(axis=1) & (xy<np.array([row["width"],row["height"]])-.5).all(axis=1)
    ok &= ~np.isin(i,view.get("large_residual_ids",[]))
    # A measured point need not have participated in parameter estimation.
    # Visibility, weights, bounds and the common five-way intersection do apply.
    pose = mimic.offset(head,view)
    actual = motion.offset(head,view)
    generic = replace(head,V=head.V+pose)
    fixed = replace(current,V=current.V+pose)
    base = fixed if manual_fit else replace(fixed,V=fixed.V-tissue)
    snap = replace(fixed,V=fixed.V+actual)
    coords = [xy]
    for surface,b in [(generic,np.zeros_like(beta)),(base,beta),(fixed,beta),(snap,beta)]:
        uv,visible = evidence.projected(surface,row,b,view)
        ok &= visible & np.isfinite(uv).all(axis=1)
        coords.append(uv)
    series=[ratios(dict(zip(i[ok],uv[ok]))) for uv in coords]
    common=set.intersection(*(set(item) for item in series))
    if not common:
        return {}, "coverage"
    return {key:dict(zip(FIELDS,[q[key] for q in series])) for key in common}, None


def measure(root,version=None):
    folder=store.version(Path(root).resolve(),version)
    head=load_head()
    beta=workflow._load_beta(folder,head)
    solution=store.load(folder/"solution.json")
    current=manual.overlay(head,solution)
    tissue=soft.offset(head,solution)
    edited=solution["method"]=="manual"
    # Do not reopen images. For v0.3 also respect the original high-quality
    # source de-duplication decision made at fit time.
    rows=[{k:v for k,v in r.items() if k!="path"} for r in store.load(folder/"observations.json")]
    views,rejected=tissue_sources.select(rows,solution["views"])
    skipped={int(k):v for k,v in solution.get("tissue",{}).get("skipped",{}).items()}
    by_index={v["index"]:v for v in views}
    values=defaultdict(list)
    labels={}
    ignored=[]
    for i,row in enumerate(rows):
        name=f"P{i+1:02d}"
        if i not in by_index or i in skipped:
            ignored.append(dict(id=name,reason=skipped.get(i,rejected.get(i,"not_aligned"))))
            continue
        block,reason=_one(head,current,beta,tissue,by_index[i],row,edited)
        if reason:
            ignored.append(dict(id=name,reason=reason))
            continue
        group=store.group_id(row)
        if group!="unknown":
            labels.setdefault(group, f"G{len(labels)+1:02d}")
        for key,data in block.items():
            values[key].append(dict(id=name,group=group,**data))
    return dict(schema=1,version=folder.name,attempted=len(rows),measured=len(rows)-len(ignored),
                manual=edited,has_tissue=bool("tissue" in solution and not edited),
                tolerance=TOL,excluded=ignored,traits=[analyze(values[k],k,labels) for k in METRICS])


def write(root,output,*,version=None,trial_blender=None):
    from .report import page
    root,output=Path(root).resolve(),Path(output).resolve()
    if output==root or output.is_relative_to(root):
        raise ValueError("请将比例报告写入工程之外的新目录")
    if output.exists():
        raise FileExistsError(str(output))
    data=measure(root,version)
    result={}
    delta=None
    if trial_blender is not None:
        from . import lip
        folder=store.version(root,data["version"])
        preview,delta=lip.study(folder)
        data["lip_study"]=preview
        result.update(lip_proposed=preview["applied"],lip_reason=preview["reason"])
    html=page(data)
    output.mkdir(exist_ok=False,parents=True)
    if delta is not None:
        result["lip_copy"]=str(lip.save_trial(folder,output,trial_blender,delta))
    with (output/"index.html").open("x",encoding="utf8") as out:
        out.write(html)
    store.save(output/"traits.json",data)
    return dict(report=str(output/"index.html"),version=data["version"],measured=data["measured"],
                count=data["attempted"],**result,message="已按同机位核对建模照片的可见比例。完整记录只保存在本机。")

