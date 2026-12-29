"""A reversible neutral layer after likeness fitting, plus per-photo snapshots."""
from dataclasses import replace
from itertools import combinations

import numpy as np

from . import arch, lip_seam, mimic, motion, tissue_basis, tissue_fit, tissue_guard, tissue_sources
from .surface import visible


ZONES = ("arch", "orbital", "malar", "buccal", "chin_pad")
_SCHEMA = "tissue-1"
_MAX = .18


def _peak(delta):
    return float(np.max(np.linalg.norm(delta,axis=1),initial=0.))


def _pack(d):
    i = np.flatnonzero(np.any(d!=0.,axis=1))
    return dict(indices=i.tolist(), offsets=d[i].tolist())


def components(h, solution):
    """Missing on legacy solutions, mandatory and checked on declared solutions."""
    if "tissue" not in solution:
        return {}
    out = {}
    try:
        layer = solution["tissue"]
        parts = layer["parts"]
        if (layer["schema"] != _SCHEMA or layer["topology"] != h.fingerprint
                or not isinstance(parts,dict) or not set(parts)<=set(ZONES)
                or layer["applied"] is not bool(parts)
                or set(layer["regions"]) != set(ZONES)):
            raise ValueError
        for region in ZONES:
            report = layer["regions"][region]
            if region not in parts:
                if report["peak_mm"] != 0.:
                    raise ValueError
                continue
            chunk = parts[region]
            ids = np.asarray(chunk["indices"])
            d = np.asarray(chunk["offsets"])
            if (ids.ndim!=1 or not len(ids) or ids.dtype.kind not in "iu"
                    or ids.min()<0 or ids.max()>=len(h.V) or not np.all(ids[1:]>ids[:-1])
                    or d.shape!=(len(ids),3) or d.dtype.kind not in "iuf"
                    or not np.isfinite(d).all() or not np.all(np.any(d!=0.,axis=1))
                    or _peak(d)>_MAX+1.e-8
                    or not np.isclose(report["peak_mm"],10.*_peak(d),rtol=0.,atol=1.e-8)):
                raise ValueError
            out[region] = np.zeros_like(h.V)
            out[region][ids] = d
        if _peak(sum(out.values(), np.zeros_like(h.V))) > _MAX+1.e-8:
            raise ValueError
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
        raise ValueError("软组织分区损坏或与当前底模不兼容") from exc
    return out


def offset(h, solution):
    return sum(components(h,solution).values(), np.zeros_like(h.V))


def _accept(h, beta, views, delta):
    if _peak(delta) > _MAX+1.e-8:
        return False
    if not tissue_guard.safe_step(h,beta,delta,[v["expression"] for v in views]):
        return False
    # Test in the exact neutral/posed composition, including old per-view keys.
    for v in views:
        posed = replace(h,V=h.V+mimic.offset(h,v)) if v.get("pose") else h
        if posed is not h and not tissue_guard.safe_step(posed,beta,delta,[v["expression"]]):
            return False
        mask = np.isin(h.ids,v.get("used_ids", h.ids))
        if not np.any(mask):
            continue
        camera = [np.asarray(v[k],float) for k in ("K","R","t")]
        origin = posed.deform(beta,v["expression"])
        if np.any(mask & visible(posed,origin,*camera) & ~visible(posed,origin+delta,*camera)):
            return False
    return True


def compute(h, rows, beta, views):
    """h already includes all prior neutral offsets. Never read check images."""
    keep, dropped = tissue_sources.select(rows,views)
    evidence = {}
    proposals = tissue_fit.propose(h,rows,beta,keep,evidence=evidence)
    proposals["arch"] = arch.propose(h,rows,beta,keep)
    accepted, reports = {}, {k:dict(proposals[k][1]) for k in ZONES}
    total = np.zeros_like(h.V)
    # The indirect under-eye continuation must pass at exactly the same
    # strength as its parent. They remain independent manual keys afterward.
    for block in (("arch",), ("malar","orbital"), ("buccal",), ("chin_pad",)):
        region=block[0]
        if not np.any(proposals[region][0]):
            continue
        status="geometry"
        # The arch has already been scored with dynamic intersections and
        # never overlaps the anterior fields. Do not rescale that score.
        for factor in ((1.,) if region=="arch" else (1.,.70,.45)):
            parts={k:proposals[k][0]*factor for k in block if np.any(proposals[k][0])}
            isolated=sum(parts.values(),np.zeros_like(h.V))
            trial=total+isolated
            if not _accept(h,beta,views,isolated) or (accepted and not _accept(h,beta,views,trial)):
                continue
            # Every subset is available in the editable neutral. A neighboring
            # key must never be needed to hide an unsafe isolated key.
            fields=list(accepted.values())+list(parts.values())
            if any(not tissue_guard.safe_step(h,beta,sum(subset))
                   for size in range(1,len(fields)) for subset in combinations(fields,size)):
                continue
            scores={k:tissue_fit.final_score(h,rows,beta,keep,evidence[k],trial)
                    for k in (*accepted,*parts) if k in evidence}
            if any(value is None for value in scores.values()):
                status="regression"
                continue
            accepted.update(parts)
            total=trial
            for k in parts:
                report=reports[k]
                report["factor"]=factor
                if "coefficients_cm" in report:
                    report["coefficients_cm"]=(np.array(report["coefficients_cm"])*factor).tolist()
            for k,score in scores.items():
                reports[k]["score"]=score
            break
        else:
            for k in block:
                reports[k].update(reason=status,depth=False)
                reports[k].pop("coefficients_cm",None)
                reports[k].pop("score",None)
    applied={}
    for k in ZONES:
        report=reports[k]
        if k in accepted:
            applied[k]=_pack(accepted[k])
            report["peak_mm"]=10.*_peak(accepted[k])
        else:
            report["peak_mm"]=0.
            if "score" in report:
                report["proposal_score"]=report.pop("score")
    return dict(schema=_SCHEMA, topology=h.fingerprint, applied=bool(applied),
                parts=applied, regions=reports, frames=len(keep),
                skipped={str(k):v for k,v in dropped.items()},peak_mm=10.*_peak(total))


def pose(h, beta, view, row):
    """Estimate only the incremental correction on this photo's old snapshot."""
    posed = replace(h,V=h.V+mimic.offset(h,view))
    layer = motion.estimate(posed,beta,view,row)
    layer = motion.transition(posed,beta,view,row,layer)
    layer = lip_seam.refine(posed,beta,view,row,layer)
    if layer is None:
        return None
    d = motion.offset(posed,dict(view,motion=layer))
    if tissue_guard.safe_step(posed,beta,d,[view["expression"]]):
        return layer
    return None


def brushes(h,beta):
    """Independent manual controls never enter the automatic solution."""
    return tissue_basis.sculpt(h,beta)

