"""Self-contained side-by-side structural review, including optional expression cues."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np

from .camera import project
from . import accents, mimic, motion
from .raster import render


SKIN = Path(__file__).resolve().parents[2] / "assets" / "likeness.html"
LABELS = dict(eyes="眼睑和眼角",nose="鼻部",lips="唇形",chin="下巴",jaw="下颌轮廓")
REASONS = dict(excluded="本次未选此区",weak_support="有效机位不足", little_signal="变化太小", inconsistent="不同照片的证据不一致",
               regression="局部误差可能增大",limit="超过位移上限",geometry="几何检查未通过",visibility="会失去原先可见的测点")


def notes(detail, gaze_count, n, actions):
    messages = []
    for zone, label in LABELS.items():
        if zone not in detail["regions"]:
            continue
        r = detail["regions"][zone]
        if r["reason"] != "accepted":
            messages.append(f"{label}保留原形，{REASONS.get(r['reason'],'证据不足')}。")
            continue
        support = f"{r['views']} 张有效照片"
        depth = "有斜角支持部分纵深" if r["depth"] else ("沿眼球弧度调整" if zone=="eyes" else "仅调整正面形状")
        side = "保留重复出现的左右差异" if r["asymmetry"] else "左右对称修正"
        messages.append(f"{label}用 {support}，{depth}，{side}。")
    if detail.get("brow_profile"):
        messages.append(f"有 {detail['brow_profile']['views']} 张照片提供眉部浓淡参考。眉线可能受妆容、眼镜或阴影影响。")
    if detail.get("contrast"):
        messages.append("明暗层用至少两张照片估计睑缘或唇部的相对亮度，可能包含妆容和光照。没有贴图或牙齿模型。")
    if not detail["applied"]:
        messages.insert(0,"本轮结构未变，对照两侧使用相同几何。可以单独检查眉形与视线。")
    messages.append(f"{n} 个机位中有 {gaze_count} 个能估计视线。其余机位沿用中性方向。")
    messages.append(f"{actions} 个机位对眼睑开合、唇缝或嘴角做了单独修正。动作只保存在对应的照片快照里。")
    messages.append("本页只回看建模照片。几何对照共享表情和机位，初看不叠加眉形与视线。")
    return messages


def focus(h,beta,view,crop):
    points=h.anchors(h.deform(beta,view["expression"]))
    uv=(project(points,view["K"],view["R"],view["t"])+.5-np.asarray(crop[:2]))/crop[2]
    result={}
    for key,roles,border in (("eyes",("lid","corner","brow"),.06),
                             ("nose",("nose","bridge"),.047),("mouth",("lip","chin"),.05)):
        xy=uv[np.isin(h.roles,roles)]
        side=min(1.,max(.24,float(np.ptp(xy,axis=0).max())+2*border))
        center=(xy.min(0)+xy.max(0))*.5
        pos=np.clip(center-.5*side,0.,1.-side)
        result[key]=[*pos.tolist(),side,side]
    return result


def write(folder,title,detail,cards,frames,before,after,beta,guide,size):
    """Use the same visible crop, lighting and pose as the standard review."""
    variants=[]
    count=0
    tone=accents.mask(after,detail.get("contrast"))
    for card,(view,crop) in zip(cards,frames,strict=True):
        i=view["index"]+1
        gaze=view.get("gaze")
        count+=int(gaze is not None)
        def paint(name,h,**options):
            file=f"{name}-{i:03d}.png"
            (folder/file).write_bytes(render(h,beta,view,crop,size,**options))
            return file
        old=paint("prior",before) if detail["applied"] or not np.array_equal(before.V,after.V) else card["mesh"]
        moving=accents.follow(after,beta,view,guide)
        brow=paint("brow",after,brows=moving) if moving is not None else None
        study=paint("tone",after,tone=tone) if tone is not None else None
        eyes=paint("gaze",after,gaze=gaze) if gaze is not None else None
        posed=(replace(after,V=after.V+mimic.offset(after,view)+motion.offset(after,view))
               if view.get("pose") or view.get("motion") else after)
        pose=paint("pose",posed) if posed is not after else None
        both=(paint("full",posed,brows=moving,gaze=gaze,tone=tone)
              if sum(map(bool,(eyes,brow,pose,study)))>=2 else None)
        variants.append(dict(id=f"P{i:02d}",photo=card["photo"],mirror=card["mirror"],ref=card["ref"],
                             before=old,after=card["mesh"],brow=brow,gaze=eyes,pose=pose,tone=study,full=both,
                             focus=focus(after,beta,view,crop)))
    actions=sum(c["pose"] is not None for c in variants)
    payload=json.dumps(dict(title=title,notes=notes(detail,count,len(frames),actions),cards=variants),
                       allow_nan=False,ensure_ascii=False,separators=(",",":"))
    safe=payload.replace("&","\\u0026").replace("<","\\u003c").replace(">","\\u003e")
    page=SKIN.read_text(encoding="utf8").replace("__LIKENESS_DATA__",safe)
    (folder/"likeness.html").write_text(page,encoding="utf8")
    return dict(applied=detail["applied"],gaze_views=count,pose_views=actions,contrast=tone is not None,regions=detail["regions"])
