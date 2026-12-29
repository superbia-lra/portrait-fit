"""Held-out regional checks on new sessions, using a frozen neutral shape.

The detector predicts all points jointly. These are excluded correspondences,
not anatomy scans, a measure of identity or an independent human judgment.
Never read the ordinary check's alignment, previews or fitting residuals.
"""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import fit, gaze, link_review, link_solver, linkage, manual, mimic, motion, soft, store
from .camera import project
from .evidence import height
from .surface import visible

PROBES = dict(
    eyes=(157,384,154,381,161,388,163,390),
    fold=(48,278,49,279,60,290,97,326),
    cheek=(101,330,116,345,123,352,187,411),
    mouth=(40,270,39,269),
)
IDS = sum(PROBES.values(),())
_ROLES = ("corner","lid","bridge","brow","lip","cheek","forehead","nose","chin")
_STATS = ("mean_pct","median_pct","p90_pct")


def masked(row):
    """Erase the evaluation coordinates even from the optional gaze input."""
    if row.get("status")!="ok":
        return dict(status="skip",reason=row.get("reason") or "not_measured")
    out = {k:row[k] for k in ("width","height","sha256","pixel_hash","status",
                               "source","group","asymmetry_allowed") if k in row}
    out["transform"] = {k:row["transform"][k] for k in ("roi","mirror")
                        if k in row.get("transform",{})}
    probes = set(IDS)
    for field in ("xy","raw_xy","weights"):
        if field in row:
            empty = 0. if field=="weights" else [0.,0.]
            out[field] = [empty if i in probes else row[field][i] for i in range(478)]
    # Exclusions still apply to the appearance guide. Neither edits nor
    # sparse measurements are eligible for a new automatic expression test.
    if row.get("option",{}).get("exclude"):
        out["option"] = dict(exclude=list(row["option"]["exclude"]))
    return out


def _errors(h,v,view,row):
    c = [np.asarray(view[k],float) for k in ("K","R","t")]
    pred = project(h.anchors(v),*c)
    ok = visible(h,v,*c) & np.isin(h.ids,IDS)
    target = np.asarray(row["xy"],float)[h.ids]
    limit = np.asarray([row["width"], row["height"]])-.5
    for p in (pred,target):
        ok &= np.isfinite(p).all(1) & (p>=-.5).all(1) & (p<limit).all(1)
    w = np.asarray(row["weights"],float)[h.ids]
    ok &= np.isfinite(w) & (w>=.2)
    e = np.linalg.norm(pred-target,axis=1)
    return {int(k):float(d) for k,d in zip(h.ids[ok],e[ok],strict=True)}


def scores(old, new, scale):
    out = {}
    for name,ids in {**PROBES,"all":IDS}.items():
        a,b = set(old)&set(ids), set(new)&set(ids)
        common = sorted(a&b)
        entry = dict(common=len(common), common_ids=common,
                     lost=sorted(a-b),gained=sorted(b-a),planned=len(ids))
        for kind,src in (("base",old), ("candidate",new)):
            raw = [src[i] for i in common]
            values = np.asarray(raw)*100./scale
            entry[kind] = dict(errors_px=raw,
                mean_pct=float(values.mean()) if raw else None,
                median_pct=float(np.median(values)) if raw else None,
                p90_pct=float(np.percentile(values,90)) if raw else None)
        out[name] = entry
    return out


def summary(reports):
    """Equal weight per named group. Keep tails, omissions and losses visible."""
    total = {}
    for key in (*PROBES,"all"):
        groups = defaultdict(list)
        common = lost = gained = 0
        for item in reports:
            if item["status"]!="ok":
                continue
            s = item["scores"][key]
            common += s["common"]
            lost += len(s["lost"])
            gained += len(s["gained"])
            if s["common"]:
                groups[item["group"]].append(s)
        info = dict(common=common,lost=lost,gained=gained,groups=len(groups))
        for method in ("base","candidate"):
            info[method] = {}
            for stat in _STATS:
                values = [np.mean([s[method][stat] for s in bucket]) for bucket in groups.values()]
                info[method][stat] = float(np.mean(values)) if values else None
        total[key] = info
    return total


def estimate(h, beta, row, index):
    """One shared camera and coarse expression from the permitted measurements."""
    views = fit.align([row],beta,head=h,roles=_ROLES)
    if not views:
        return None, None, "alignment_failed"
    view = dict(views[0],index=index)
    if not set(IDS).isdisjoint(view["used_ids"]):
        raise ValueError("表情检查点进入拟合")
    pose = mimic.estimate(h,beta,view,row)
    if pose is not None:
        view["pose"] = pose
    axes = gaze.estimate(h,beta,view,row)
    if axes is not None and pose is not None:
        axes = gaze.estimate(replace(h,V=h.V+mimic.offset(h,view)),beta,view,row)
    if axes is not None:
        view["gaze"] = axes
    extra = soft.pose(h,beta,view,row)
    if extra is not None:
        view["motion"] = extra
    obs,reason = link_solver.prepare(h,beta,view,row)
    return view,obs,reason


def compare(h,beta,view,obs,reason,profile,*,independent=False):
    if obs is None:
        return view, linkage._empty(view["index"],reason)
    fields,note = link_solver.finish(h,beta,view,obs,profile,independent=independent)
    if fields:
        view = dict(view,linkage=linkage.pack(h,fields))
    return view,note


def measure(h,beta,view,row,scale):
    before = h.deform(beta,view["expression"])+mimic.offset(h,view)+motion.offset(h,view)
    after = before+linkage.offset(h,view)
    return scores(_errors(h,before,view,row),_errors(h,after,view,row),scale)


def eligibility(row,kind):
    if row.get("status")!="ok":
        return row.get("reason") or "not_measured"
    if kind!="fresh":
        return kind
    if store.group_id(row)=="unknown":
        return "unverified"
    if (row.get("source") not in ("detector","detector_window")
            or row.get("option",{}).get("corrections")):
        return "ineligible_source"
    if not height(row):
        return "no_scale"
    return None


def evaluate(head,result,rows,kinds):
    linkage.validate(head,result)
    h = manual.overlay(head,result)
    beta = result["beta"]
    profile = result["linkage"].get("profile",{})
    views,notes,reports = [],[],[]
    for i,(row,kind) in enumerate(zip(rows,kinds,strict=True)):
        status = eligibility(row,kind)
        report = dict(index=i,group=store.group_id(row),kind=kind,status=status)
        reports.append(report)
        if status:
            continue
        shared, obs, reason = estimate(h,beta,masked(row),i)
        if shared is None:
            report["status"] = reason
            continue
        view,note = compare(h,beta,shared,obs,reason,profile)
        views.append(view)
        notes.append(note)
        scale = height(row)
        report.update(status="ok",scale_px=scale,applied="linkage" in view,
                      reason=note["reason"],prior_used=note["prior_used"],
                      joint_edges=note.get("joint_edges",[]),
                      roll_limited=bool(note.get("roll_limited")),
                      transition=note.get("transition"),
                      mouth_fit=note["regions"]["mouth"].get("curve"),
                      active=[k for k,v in note["regions"].items() if v["applied"]],
                      yaw=float(view["yaw"]),scores=measure(h,beta,view,row,scale))
    info = dict(schema=linkage.SCHEMA,applied=any("linkage" in v for v in views),views=notes)
    trial = dict(result,views=views,linkage=info)
    linkage.validate(head,trial)
    stats = dict(schema="expression-holdout-1",probes=PROBES,roles=_ROLES,
                 scale="100 * pixels / distance(168,152)", aggregation="mean of session means",
                 views=reports,summary=summary(reports))
    return trial,stats


def write(folder,head,result,rows,kinds,*,guide=None,credit=None):
    trial,stats = evaluate(head,result,rows,kinds)
    link_review.write(folder,head,trial,rows,credit=credit,guide=guide,heldout=True)
    store.save(Path(folder)/"expression-metrics.json",stats)
