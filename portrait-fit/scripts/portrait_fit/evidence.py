"""Auditable geometric evidence. A pixel residual is not an identity score."""
import numpy as np
from scipy.spatial.distance import cdist

from .camera import project
from .surface import visible, contour_contacts

# The whole region is held out during alignment, including scale normalization.
CHECK_ROLES = ("nose", "chin", "outline")
ALIGN_ROLES = ("corner", "lid", "bridge", "brow", "lip", "cheek", "forehead")
SCORING_VERSION = "surface-v1"
JAW_SEGMENTS = ((234,93,132,58,172,136,150,149,176,148),
                (454,323,361,288,397,365,379,378,400,377))


def height(row):
    """Freeze scale in the reference, independently of either mesh's coverage."""
    w = np.asarray(row["weights"])
    if min(w[168], w[152]) <= 0:
        return None
    a, b = np.asarray(row["xy"], float)[[168, 152]]
    d = float(np.linalg.norm(a-b))
    return d if np.isfinite(d) and d > 1 else None


def _stats(errors, h):
    values = list(map(float, errors))
    med, p90 = map(float, np.percentile(values, [50, 90])) if values else (None, None)
    return dict(median_px=med, p90_px=p90,
                median_over_h=med/h if h and med is not None else None,
                p90_over_h=p90/h if h and p90 is not None else None,
                small_sample=len(values) < 6, individual_px=values if len(values) < 6 else None)


def compare(base, candidate, ids, h):
    planned = set(map(int, ids))
    before, after = planned & set(base), planned & set(candidate)
    common = sorted(before & after)
    return dict(planned=len(planned), common=len(common), common_ids=common,
                base_valid=len(before), candidate_valid=len(after),
                lost=sorted(before-after), gained=sorted(after-before),
                base=_stats((base[i] for i in common), h),
                candidate=_stats((candidate[i] for i in common), h))


def curve_error(first, second, samples=32):
    """Equal arc-length samples, then both directed nearest distances equally."""
    def sample(xy):
        if len(xy) < 2:
            return None
        p = np.asarray(xy, dtype=float)
        length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if not np.isfinite(length[-1]) or length[-1] < 1e-6:
            return None
        x = np.linspace(0, length[-1], samples)
        return np.stack([np.interp(x, length, col) for col in p.T], axis=1)
    a, b = sample(first), sample(second)
    if a is None or b is None:
        return None
    d = cdist(a, b)
    ab, ba = d.min(axis=1), d.min(axis=0)
    return dict(reference_to_mesh=float(ab.mean()), mesh_to_reference=float(ba.mean()),
                mean_px=float((ab.mean()+ba.mean())/2), p90_px=float(np.percentile(np.r_[ab,ba],90)))


def projected(head, row, beta, view):
    K, R, t = [np.asarray(view[k], dtype=float) for k in ("K", "R", "t")]
    t = t.ravel()
    V = head.deform(beta, view["expression"])
    xy = np.asarray(row["xy"], float)[head.ids]
    active = (np.asarray(row["weights"])[head.ids] > 0) & np.isfinite(xy).all(axis=1)
    pts = head.anchors(V)
    ok = visible(head, V, K, R, t)
    a, b, w, valid = contour_contacts(head, V, K, R, t, np.where(active[:,None], xy, np.nan))
    pts[valid] = V[a[valid]]*(1-w[valid,None]) + V[b[valid]]*w[valid,None]
    ok = np.where(head.roles == "outline", valid, ok)
    uv = project(pts, K, R, t)
    ok &= (uv >= -.5).all(axis=1) & (uv < np.array([row["width"], row["height"]])-.5).all(axis=1)
    return uv, ok & active


def pose_yaw(view):
    origin = -np.asarray(view["R"]).T @ np.asarray(view["t"]).ravel()
    return float(np.rad2deg(np.arctan2(origin[0], origin[2])))


def _matched_segments(ids, reference, first, second):
    result = []
    for segment in JAW_SEGMENTS:
        part = []
        for mp_id in (*segment, None):
            if mp_id in ids:
                part.append(mp_id)
                continue
            if len(part) >= 3:
                ref = [reference[i] for i in part]
                result.append(dict(ids=part, base=curve_error(ref, [first[i] for i in part]),
                                   candidate=curve_error(ref, [second[i] for i in part])))
            part = []
    return result


def review_view(head, row, base, old, candidate, new, *, check, reference_head=None):
    """An independent comparison must use ALIGN_ROLES only when solving both views."""
    h = height(row)
    xy = np.asarray(row["xy"], float)
    roles = CHECK_ROLES if check else tuple(dict.fromkeys(head.roles.tolist()))
    keep = np.isin(head.roles, roles) & (np.asarray(row["weights"])[head.ids] > 0)
    ids = head.ids[keep].tolist()

    def errors(beta, view, geometry):
        uv, ok = projected(geometry, row, beta, view)
        points = {int(i): p for i, p in zip(head.ids[ok & keep], uv[ok & keep])}
        return {i: float(np.linalg.norm(p-xy[i])) for i,p in points.items()}, points

    left, before = errors(base, old, reference_head or head)
    right, after = errors(candidate, new, head)
    regions = {role: compare(left, right, head.ids[keep & (head.roles == role)], h) for role in roles}
    # Keep outliers in the scores. Count support for depth more conservatively.
    outliers = set(new.get("large_residual_ids", ()))
    scale = new.get("robust_scale_px")
    if scale is not None:
        outliers.update(k for k, residual in right.items() if residual > 2*scale)
    accepted = set(right) - outliers
    if not check and "used_ids" in new:
        accepted.intersection_update(new["used_ids"])
    for role in roles:
        regions[role]["reliable"] = len(accepted.intersection(head.ids[head.roles == role]))
    # Surface contacts and anatomical points have different meanings. Keep separate.
    ordinary = head.ids[keep & (head.roles != "outline")]
    segments = _matched_segments(set(left) & set(right), xy, before, after)
    return dict(ids=ids, scale_px=h, yaw=pose_yaw(new), regions=regions, jaw_segments=segments,
                all=compare(left, right, ordinary, h), scoring=SCORING_VERSION,
                mode="check" if check else "development")


def coverage(reports):
    """This is a conservative angular-coverage heuristic, not a confidence interval."""
    result = {}
    for region in dict.fromkeys(k for report in reports for k in report["regions"]):
        angles = []
        for r in reports:
            evidence = r["regions"].get(region,{})
            if evidence.get("reliable", evidence.get("candidate_valid",0)) >= 2:
                angles.append(float(r["yaw"]))
        spread = max(angles) - min(angles) if angles else 0.
        result[region] = dict(views=len(angles), spread=spread, front=any(abs(a) <= 22 for a in angles),
                              oblique=any(abs(a) >= 32 for a in angles),
                              depth_supported=spread >= 30 and any(abs(a) >= 32 for a in angles))
    return result

