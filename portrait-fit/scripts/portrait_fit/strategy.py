"""One recommended development solution plus a separately fitted small baseline."""
from dataclasses import replace
from time import monotonic
import numpy as np

from .evidence import ALIGN_ROLES, review_view
from .fit import fit

MACRO = ("head_width", "lower_face_height", "jaw_width", "chin_depth",
         "eye_spacing", "nose_width", "nose_depth", "mouth_width")


def _eligible(result, head):
    if not result["converged"] or not result["views"] or result["beta"] is None:
        return False
    if any(head.surface_issues(head.deform(result["beta"])).values()):
        return False
    return any(d["converged"] for d in result["diagnostics"]["branches"])


def choose(rows, *, head, timeout):
    """A single-start, 8-control fit first. Keep the rest of the budget for full fit.

    Both routes have the same local expression model. This isolates how much
    flexibility the shared structure needs. No user feedback or check data here.
    """
    if not np.isfinite(timeout):
        raise ValueError("Expected a finite time budget")
    deadline=monotonic()+timeout
    mask=np.isin(head.shape_names,MACRO)
    if int(mask.sum())!=len(MACRO):
        raise ValueError("通用头模与大形控制不相容")
    small=replace(head, dV=head.dV[mask], d_eyes=head.d_eyes[mask],
                  shape_names=tuple(np.asarray(head.shape_names)[mask].tolist()))
    simple=fit(rows,head=small,timeout=max(0.,timeout*.32),focal_scales=(1.4,))
    simple.update(method="macro8",controls=list(small.shape_names))
    if simple["beta"] is not None:
        expanded=np.zeros(len(head.dV))
        expanded[mask]=simple["beta"]
        simple["beta"]=expanded.tolist()
    full=fit(rows,head=head,timeout=max(0.,deadline-monotonic()))
    if _eligible(full, head):
        full.update(coarse=simple, selection=dict(fallback=False, reason="joint_converged"))
        return full
    if _eligible(simple, head):
        simple.update(selection=dict(fallback=True,reason="only_macro8_converged",
                                     full_diagnostics=full["diagnostics"]))
        return simple
    full.update(coarse=simple,selection=dict(fallback=False,reason="no_eligible_geometry"),
                converged=False,method="failed",beta=None,views=[])
    return full


def comparison(head, rows, baseline, candidate, *, check, reference_head=None):
    """Score the two frozen versions on the same visible points in each view."""
    allowed=set(head.ids[np.isin(head.roles,ALIGN_ROLES)].tolist())
    if check:
        for view in (*baseline["views"], *candidate["views"]):
            if not view.get("used_ids") or set(view["used_ids"])-allowed:
                raise ValueError("比较时机位估计和评分部位必须分开")
    old={v["index"]:v for v in baseline["views"]}
    reports=[]
    for view in candidate["views"]:
        index=view["index"]
        if index in old:
            r=review_view(head, rows[index], baseline["beta"], old[index],
                          candidate["beta"], view, check=check,reference_head=reference_head)
            reports.append({"index":index, **r})
    return reports

