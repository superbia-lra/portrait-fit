"""Verified per-photograph residual fields. Neutral identity never consumes these offsets."""
from __future__ import annotations

import numpy as np

SCHEMA = "linkage-1"
REGIONS = ("eyes", "fold", "cheek", "mouth")
MAX_CM = .20


def _peak(d):
    return float(np.linalg.norm(d, axis=1).max())


def components(head, view):
    """Decode an untrusted sparse record. Repeated indices across different regions are legal."""
    if "linkage" not in view:
        return {}
    layer = view["linkage"]
    try:
        if (not isinstance(layer, dict) or set(layer) != {"schema", "topology", "parts"}
                or layer["schema"] != SCHEMA or layer["topology"] != head.fingerprint):
            raise ValueError
        parts = layer["parts"]
        if not isinstance(parts, dict) or not parts or not set(parts) <= set(REGIONS):
            raise ValueError
        decoded = {}
        total = np.zeros_like(head.V)
        for name in REGIONS:
            if name not in parts:
                continue
            item = parts[name]
            if not isinstance(item, dict) or set(item) != {"indices", "offsets"}:
                raise ValueError
            ids, values = item["indices"], item["offsets"]
            if (not isinstance(ids, list) or not 0 < len(ids) <= len(head.V)
                    or not all(type(i) is int and 0 <= i < len(head.V) for i in ids)
                    or any(i >= j for i, j in zip(ids, ids[1:]))
                    or not isinstance(values, list) or len(values) != len(ids)
                    or not all(isinstance(x, list) and len(x) == 3
                               and all(type(y) in (int, float) for y in x) for x in values)):
                raise ValueError
            a = np.asarray(values, dtype=float)
            if (not np.isfinite(a).all() or np.any(abs(a) > MAX_CM)
                    or _peak(a) > MAX_CM or not np.all(np.any(a != 0., axis=1))):
                raise ValueError
            d = np.zeros_like(head.V)
            d[ids] = a
            total += d
            decoded[name] = d
        if _peak(total) > MAX_CM:
            raise ValueError
        # A cancelling third slider must not conceal an unsafe subset.
        if len(decoded)>2:
            from itertools import combinations
            for n in range(2,len(decoded)):
                if any(_peak(sum(group))>MAX_CM for group in combinations(decoded.values(),n)):
                    raise ValueError
        return decoded
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
        raise ValueError("分区表情与现有头模不符或位移超界") from exc


def offset(head, view):
    return sum(components(head, view).values(), np.zeros_like(head.V))


def pack(head, parts):
    if not set(parts) <= set(REGIONS):
        raise ValueError("未知联动区域")
    fields = {}
    for region, delta in parts.items():
        a = np.asarray(delta, float)
        if a.shape != head.V.shape:
            raise ValueError("联动网格长度不符")
        ids = np.flatnonzero(np.any(a != 0., axis=1))
        if ids.size:
            fields[region] = dict(indices=ids.tolist(), offsets=a[ids].tolist())
    if not fields:
        return None
    layer = dict(schema=SCHEMA, topology=head.fingerprint, parts=fields)
    components(head, {"linkage": layer})
    return layer


def validate(head, result):
    """Catch orphaned motion, incomplete metadata or a view shifted by sorting."""
    views = result.get("views", ())
    if "linkage" not in result:
        if any("linkage" in v for v in views):
            raise ValueError("缺少联动汇总")
        return
    bad = "联动记录、版本与快照不符"
    info = result["linkage"]
    if (not isinstance(info, dict) or info.get("schema") != SCHEMA
            or "tissue" not in result or "detail" not in result
            or not isinstance(info.get("views"), list) or len(info["views"]) != len(views)):
        raise ValueError(bad)
    total = False
    seen = set()
    for v, note in zip(views, info["views"], strict=True):
        idx = v["index"]
        if (not isinstance(note, dict) or idx in seen or type(note.get("index")) is not int
                or note["index"] != idx or not isinstance(note.get("regions"), dict)
                or set(note["regions"]) != set(REGIONS)):
            raise ValueError(bad)
        seen.add(idx)
        fields = components(head, v)
        for region in REGIONS:
            summary = note["regions"][region]
            if not isinstance(summary, dict) or summary.get("applied") is not (region in fields):
                raise ValueError(bad)
        total |= bool(fields)
    if info.get("applied") is not total:
        raise ValueError(bad)


def check_assets(head):
    from .link_basis import load_units
    load_units(head)


def _empty(index, reason):
    return dict(index=int(index), reason=reason, prior_used=False, regions={
        k: dict(reason=reason, peak_mm=0., applied=False) for k in REGIONS})


def apply(head, rows, result):
    """Add only the new layer. Failure leaves the input solution unmodified."""
    from copy import deepcopy
    from . import link_solver, tissue_sources
    from .manual import overlay
    if "linkage" in result or "tissue" not in result or "detail" not in result:
        raise ValueError("需要尚未叠加联动的完整软组织版本")
    validate(head, result)
    h = overlay(head, result)
    beta = result["beta"]
    views = deepcopy(result["views"])
    selected, dropped = tissue_sources.select(rows, views)
    observations, references = {}, {}
    skipped = result["tissue"].get("skipped", {})
    for view in selected:
        i = view["index"]
        if skipped.get(str(i)) == "source_conflict":
            dropped[i] = "source_conflict"
            continue
        obs, reason = link_solver.prepare(h, beta, view, rows[i])
        if obs is None:
            dropped[i] = reason
        else:
            observations[i] = obs
            references[i] = link_solver.finish(h,beta,view,obs,{})
    records = [link_solver.learnable(obs,references[i]) for i,obs in observations.items()]
    reports = []
    for view in views:
        i = view["index"]
        if i not in observations:
            reports.append(_empty(i,dropped.get(i,"ineligible_source")))
            continue
        obs = observations[i]
        prior = link_solver.learn(records,exclude=obs.record["group"])
        fields, report = link_solver.finish(h,beta,view,obs,prior,reference=references[i])
        if fields:
            view["linkage"] = pack(h,fields)
        reports.append(report)
    info = dict(schema=SCHEMA, applied=any("linkage" in v for v in views),
                profile=link_solver.learn(records), views=reports)
    validate(head,dict(result,views=views,linkage=info))
    result.update(views=views,linkage=info)
    return result


def after_edit(head, result):
    """Keep an edited sculpture. Discard only unsafe snapshots and stale learned responses."""
    if "linkage" not in result:
        return
    from . import link_guard
    from .manual import overlay
    validate(head, result)
    h = overlay(head, result)
    info = result["linkage"]
    lost = set(result["diagnostics"].get("dropped_actions", []))
    lost.update(result["diagnostics"].get("dropped_motion", []))
    removed = []
    for i, v in enumerate(result["views"]):
        if "linkage" not in v:
            continue
        if v["index"] in lost or not link_guard.safe(h, result["beta"], v, components(h, v)):
            del v["linkage"]
            removed.append(v["index"])
            info["views"][i] = _empty(v["index"], "edited")
    info.update(applied=any("linkage" in v for v in result["views"]), profile={}, transferred=True,
                diagnostics_scope="before_manual_edit")
    result["diagnostics"]["dropped_linkage"] = removed
    validate(head, result)
