"""Read-only local proportions for revealed static comparisons.

The inspection uses only non-probe anchors. Percentages are dimensionless,
kept on the local page and never fed back to the solver or to blind votes.
The thresholds prioritize gross residuals for an artist to review.
"""
import numpy as np

from . import surface
from .camera import project


# The names describe the displayed reference, including its mirror setting.
# Sequence: two corners, upper samples, corresponding lower samples.
_ARCS = {
    "mouth": (78,308,13,14),
    "left": (33,133,160,159,158,144,145,153),
    "right": (362,263,385,386,387,380,374,373),
}
_INVALID = (AttributeError, KeyError, ValueError, TypeError, IndexError,
            OverflowError, FloatingPointError)


def _fraction(p):
    chord = p[1]-p[0]
    width = np.linalg.norm(chord)
    if not np.isfinite(p).all() or width < 1.:
        raise ValueError
    upper,lower = np.split(p[2:],2)
    along = chord / width**2
    normal = along[::-1]*[-1.,1.]
    position = (p[2:]-p[0])@along
    gap = (lower-upper)@normal
    bend = ((upper+lower)*.5-p[0])@normal
    if ((len(upper)>1 and np.any(np.diff(position.reshape(2,-1),axis=1)<.01))
            or np.min(position)<.04 or np.max(position)>.96
            or np.min(gap)<-.035 or np.max(gap)>.8 or np.max(abs(bend))>.55):
        raise ValueError
    return width,float(np.median(gap)),float(np.median(bend))


def _one(name, ids, layers, weights, used, flagged, bounds):
    mouth = name=="mouth"
    ids = list(ids)
    points = layers[:,ids]
    if (not used.issuperset(ids) or not np.isfinite(weights[ids]).all()
            or np.any(weights[ids]<.35) or not np.isfinite(points).all()
            or np.any(points<-.5) or np.any(points>=bounds-.5)):
        return {"state":"missing"}
    span = np.linalg.norm(points[0,1]-points[0,0])
    if span < (38. if mouth else 24.):
        return {"state":"small"}
    width, gap, bend = np.asarray([_fraction(p) for p in points]).T
    # A 2-D aperture can go slightly negative under rounding or tilt.
    gap = np.maximum(gap,0.)
    cautions = ["flagged"] if flagged.intersection(ids) else []
    threshold = max(1.5/span,.035 if mouth else .05)
    if abs(gap[2]-gap[0])>=threshold:
        cautions.append("too_open" if gap[2]>gap[0] else "too_closed")
    result = dict(state="ok",warnings=cautions,gap=(gap*100.).round(3).tolist())
    if mouth:
        # Positive bend means the middle sits below the line through the
        # commissures. Signed values also describe frowns and pursed lips.
        if abs(bend[2]-bend[0])>=max(1.5/span,.032):
            cautions.append("raised" if bend[2]>bend[0] else "flat")
        if abs(width[2]-span)>max(2.,span*.08):
            cautions.append("wide" if width[2]>span else "narrow")
        result.update(bend=(bend*100.).round(3).tolist(),
                      width=(width*100./span).round(3).tolist())
    return result


def _read(h,beta,view,row,total):
    if (row.get("status")!="ok" or row.get("source") not in ("detector","detector_window")
            or row.get("option",{}).get("corrections")):
        raise ValueError
    xy = np.asarray(row["xy"],float)
    w = np.asarray(row["weights"],float)
    bounds = np.array([row["width"],row["height"]],float)
    if (xy.shape!=(478,2) or w.shape!=(478,) or bounds.shape!=(2,)
            or not np.isfinite(bounds).all() or np.min(bounds)<1.):
        raise ValueError
    camera = tuple(np.asarray(view[k],float) for k in ("K","R","t"))
    eye = -camera[1].T@camera[2].ravel()
    if not np.isfinite(eye).all() or max(abs(np.degrees(np.arctan2(eye[:2],eye[2]))))>32.:
        return {k:{"state":"angle"} for k in _ARCS}
    before = h.deform(beta,view["expression"])
    if total.shape!=before.shape or not np.isfinite(total).all():
        raise ValueError
    layers = np.full((3,478,2),np.nan)
    layers[0]=xy
    used = set(view.get("used_ids",()))
    for i,verts in enumerate((before,before+total),1):
        layers[i,h.ids]=project(h.anchors(verts),*camera)
        used.intersection_update(h.ids[surface.visible(h,verts,*camera)])
    flagged = set(view.get("large_residual_ids",()))
    values = {}
    for key,ids in _ARCS.items():
        try:
            values[key]=_one(key,ids,layers,w,used,flagged,bounds)
        except _INVALID:
            values[key]={"state":"missing"}
    # A rolled portrait can reverse which eye is on the viewer's left.
    span = layers[1,[362,263]].mean(0)-layers[1,[33,133]].mean(0)
    if abs(span[0])<=.15*np.linalg.norm(span):
        values["left"]=values["right"]={"state":"angle"}
    elif span[0]<0.:
        values["left"],values["right"]=values["right"],values["left"]
    return values


def compare(base,beta,view,row,total):
    """The caller has already added manual edits, Pose and Motion to base."""
    try:
        with np.errstate(over="raise",divide="raise",invalid="raise"):
            return _read(base,beta,view,row,total)
    except _INVALID:
        return {k:{"state":"missing"} for k in _ARCS}
