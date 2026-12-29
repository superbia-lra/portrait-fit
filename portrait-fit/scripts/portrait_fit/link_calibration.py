"""Repeated, signed local response gains for one fitted head.

The input is a camera-conditioned residual after the older pose. A gain can
rescale an observed direction; it cannot propose a missing action, determine
an identity, infer physical thickness or change the neutral. Groups vote
once. The matching windows are engineering tolerances, not probabilities.
"""
from collections import defaultdict
from math import isfinite
from statistics import median

import numpy as np

from .store import group_id

# A regional response is conditional on the co-occurring adjacent action if
# enough groups support that combination. Otherwise use the mode by itself.
_NEAR = {
    "upper": ("lower",), "lower": ("malar","upper"), "malar": ("lower","buccal"),
    "buccal": ("alar","rise","malar"), "alar": ("buccal","rise","upperLip"),
    "rise": ("alar","buccal","width"), "width": ("rise",),
    "upperLip": ("lowerLip",), "lowerLip": ("upperLip",),
}


def response(pred, target, shifted, region, scale):
    """Huber IRLS gain on the projection of one already screened direction."""
    r = (target-pred)[region]
    d = (shifted-pred)[region]
    x = 1.
    for _ in range(3):
        length = np.linalg.norm(r-x*d,axis=1)
        w = np.minimum(1.,max(.65,.065*scale)/np.maximum(length,1.e-7))
        energy = float(np.sum(w[:,None]*d*d))
        if energy < max(.05,(.012*scale)**2):
            return None
        x = float(np.sum(w[:,None]*d*r)/energy)
    return max(.25,min(3.,x)) if isfinite(x) and x>0. else None


def _pose(row):
    pose = tuple(float(row[k]) for k in ("yaw","jaw","squint","purse"))
    if all(abs(v)<=b for v,b in zip(pose,(32.,.52,.49,.42))):
        return pose
    return None


def _keys(key, values):
    mode,_,side = key.partition(".")
    tag = "+" if values[key]>0 else "-"
    for other in _NEAR[mode]:
        neighbour = other+("."+side if side and not other.endswith("Lip") else "")
        v = values.get(neighbour,0.)
        if abs(v)>=.18:
            yield mode+tag+"/"+other+("+" if v>0 else "-")
    yield mode+tag


def _unique(rows):
    entries = {}
    for r in rows:
        i = r["index"]
        if i in entries and entries[i]!=r:
            entries[i] = None
        else:
            entries[i] = r
    return [r for r in entries.values() if r is not None]


def _samples(row):
    values,gains = row["values"],row.get("raw_gain",{})
    for key,v in values.items():
        if abs(v)<.18 or key not in gains:
            continue
        gain = gains[key]
        side = key.partition(".")[2]
        if side and row.get("oriented") is True:
            for pattern in _keys(key,values):
                yield pattern+"."+side,gain
        if side:
            # On selfies use one symmetric observation. A missing or reversed
            # side must not become a permanent left/right characteristic.
            partner = key[:-1]+"L"
            if (side!="R" or partner not in gains or abs(values.get(partner,0.))<.18
                    or v*values[partner]<=0.):
                continue
            other = gains[partner]
            if max(other,gain)>2.2*min(other,gain):
                continue
            gain = .5*(other+gain)
            common = set(_keys(partner,values))
        for pattern in _keys(key,values):
            if not side or pattern in common:
                yield pattern,gain


def learn(records, exclude=None):
    groups = defaultdict(lambda:defaultdict(set))
    for row in _unique(records):
        group = group_id(row)
        if group in ("unknown",group_id({"group":exclude})) or (pose:=_pose(row)) is None:
            continue
        for key,gain in _samples(row):
            if isfinite(gain) and .25<=gain<=3.:
                groups[key][group].add((*pose,gain))
    out = {}
    for name,data in sorted(groups.items()):
        votes = [median(p[-1] for p in group) for group in data.values()]
        if len(votes)>=2 and (min(votes)>1.06 or max(votes)<.94):
            out[name] = {g:[list(p) for p in sorted(group)] for g,group in sorted(data.items())}
    return out


def _estimate(history,group,pose,side):
    if group in history:
        return None
    votes = []
    for items in history.values():
        close = []
        for angle,jaw,squint,purse,gain in items:
            # Shared gains pool mirrored left/right observations, so use the
            # magnitude of yaw. Side-specific responses require signed yaw.
            a,b = (pose[0],angle) if side else (abs(pose[0]),abs(angle))
            if (abs(a-b)<=23. and abs(jaw-pose[1])<=.27
                    and abs(squint-pose[2])<=.24 and abs(purse-pose[3])<=.26):
                close.append(gain)
        if close:
            votes.append(median(close))
    if len(votes)<2 or not (min(votes)>1.06 or max(votes)<.94):
        return None
    # Temper saturation and shrink towards no correction. This is an
    # amplitude calibration, not an estimate of a muscle's strength.
    return min(1.48,max(.68,1.+.48*(median(votes)-1.)))


def gains(profile,record):
    group = group_id(record)
    if not profile or group=="unknown" or (pose:=_pose(record)) is None:
        return {}
    values,out = record["values"],{}
    for key,x in values.items():
        observed = record.get("raw_gain",{}).get(key)
        if abs(x)<.18 or observed is None:
            continue
        side = key.partition(".")[2] if record.get("oriented") is True else ""
        for pattern in _keys(key,values):
            fit = _estimate(profile.get(pattern+"."+side,{}),group,pose,side) if side else None
            if fit is None:
                fit = _estimate(profile.get(pattern,{}),group,pose,"")
            if fit is None:
                continue
            # Never push farther than the direct, current observation allows.
            if (fit-1.)*(observed-1.)>0.:
                out[key] = min(fit,observed) if fit>1. else max(fit,observed)
            break
    if record.get("oriented") is not True:
        shared_steps(values,out)
    return out


def shared_steps(values, ratios):
    """One conservative factor on two observed sides; no absent-side inference."""
    for mode in {k.partition(".")[0] for k in ratios if "." in k}:
        r,l = mode+".R",mode+".L"
        x,y = ratios.pop(r,1.)-1.,ratios.pop(l,1.)-1.
        if x*y>0. and values.get(r,0.)*values.get(l,0.)>0.:
            ratios[r] = ratios[l] = 1.+min((x,y),key=abs)
