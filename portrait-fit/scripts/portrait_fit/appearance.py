"""Optional neutral brow guides lifted from visible image points.

This layer is a static accessory. Do not feed its vertices into the solver or
evaluation. No colors or textures are sampled from reference photographs.
"""
from collections import defaultdict

import numpy as np
from scipy.interpolate import PchipInterpolator

from . import store
from .camera import project


def intersect(tri, screen, neutral, points):
    """Ray hit on a posed surface, mapped to the same neutral triangle."""
    tri = np.asarray(tri, np.int32)
    points = np.asarray(points, float)
    q = np.asarray(screen)[tri]
    lo, hi = q[:, :, :2].min(axis=1)-1.e-7, q[:, :, :2].max(axis=1)+1.e-7
    a, b = q[:, 1, :2]-q[:, 0, :2], q[:, 2, :2]-q[:, 0, :2]
    area = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
    valid = (abs(area)>1.e-12) & (q[:, :, 2].min(axis=1)>0.)
    result = np.full((len(points), 3), np.nan)
    for i, (x, y) in enumerate(points):
        ids = np.where(valid & (lo[:, 0]<=x) & (hi[:, 0]>=x) & (lo[:, 1]<=y) & (hi[:, 1]>=y))[0]
        if not len(ids):
            continue
        dx, dy = x-q[ids, 0, 0], y-q[ids, 0, 1]
        s = (dx*b[ids, 1]-dy*b[ids, 0])/area[ids]
        t = (dy*a[ids, 0]-dx*a[ids, 1])/area[ids]
        bary = np.column_stack([1.-s-t, s, t])
        ok = bary.min(axis=1) >= -1.e-7
        if not ok.any():
            continue
        ids = ids[ok]
        w = bary[ok]/q[ids, :, 2]
        j = np.argmax(w.sum(axis=1))
        result[i] = (w[j]/w[j].sum()) @ neutral[tri[ids[j]]]
    return result


_SIDES = ([107, 66, 105, 63, 70, 55, 65, 52, 53, 46],
          [336, 296, 334, 293, 300, 285, 295, 282, 283, 276])


def _posed_screen(h, beta, v):
    r = np.asarray(v["R"])
    t = np.asarray(v["t"]).reshape(3)
    posed = h.deform(beta, v["expression"])
    return np.column_stack([project(posed, v["K"], r, t), posed @ r[2]+t[2]])


def _lift(tri, screen, neutral, xy, sign):
    # Intersect in the posed view and reuse the material coordinates at rest.
    p = intersect(tri, screen, neutral, xy)
    p[:, 0] *= sign
    if (not np.isfinite(p).all() or p[:, 2].min()<3.5 or
            p[:, 0].min()<.15 or p[:, 0].max()>7.3):
        return None
    x, y = (.5*(p[:5, :2]+p[5:, :2])).T
    if y.min()<.8 or y.max()>3.9 or np.any(np.diff(x)<.08) or x[-1]-x[0]<2.3:
        return None
    return x, y, p[:5, 1]-p[5:, 1]


def _guide(tri, neutral, h, beta, v, row):
    if abs(v["yaw"])>42.:
        return None
    screen = _posed_screen(h, beta, v)
    sides = []
    for sign, ids in zip((-1., 1.), _SIDES):
        if np.any(np.asarray(row["weights"])[ids]<=0):
            continue
        lifted = _lift(tri, screen, neutral, np.asarray(row["xy"])[ids], sign)
        if lifted is not None:
            x, y, gap = lifted
            sides.append(np.stack([x, y, np.clip(.76*gap, .22, .67)]))
    return np.mean(sides, axis=0) if sides else None


def old_brows(h, beta, views, rows):
    """Return two symmetric tapered guides when frontal observations support them."""
    tri = np.vstack([h.F[:, [0, 1, 2]], h.F[:, [0, 2, 3]]])
    neutral = h.deform(beta)
    guides = []
    for v in views:
        guide = _guide(tri, neutral, h, beta, v, rows[v["index"]])
        if guide is not None:
            guides.append(guide)
    if not guides:
        return None
    x, mid, thick = np.median(guides, axis=0)
    u = np.linspace(0., 1., 49)
    X = x[0]+u*(x[-1]-x[0])
    center = PchipInterpolator(x, mid)(X)
    width = PchipInterpolator(x, thick)(X)
    width *= np.interp(u, [0., .06, .49, .75, .91, 1.], [.3, .96, 1., .75, .45, .04])
    lateral = np.linspace(-1., 1., 5)
    Y = center[:, None]+width[:, None]*.5*lateral
    points = np.column_stack([np.repeat(X, len(lateral)), Y.ravel()])
    # Orthographic frontal projection. Map the ribbon back to the skin.
    screen = np.column_stack([neutral[:, :2], 1.e6-neutral[:, 2]])
    V = intersect(tri, screen, neutral, points)
    if not np.isfinite(V).all() or V[:, 2].min()<3.5:
        return None
    V[:, 2] += .058+.042*np.tile(1.-lateral**2, len(X))
    grid = np.arange(len(V)).reshape(Y.shape)
    a = grid[:-1, :-1].ravel()
    b = grid[1:, :-1].ravel()
    F = np.vstack([np.stack([a, b, b+1], axis=1), np.stack([a, b+1, a+1], axis=1)])
    return {"V": np.vstack([V, V*[-1., 1., 1.]]),
            "F": np.vstack([F, F[:, ::-1]+len(V)]).astype(np.int32), "views": len(guides)}


def _measure(tri, neutral, h, beta, v, row):
    """Return the shared guide, quality, optional left-minus-right, and rest score."""
    yaw = v["yaw"]
    if row.get("status", "ok") != "ok" or not np.isfinite(yaw) or abs(yaw) > 42.:
        return None
    screen = _posed_screen(h, beta, v)
    visible = set(v.get("used_ids", h.ids))
    residuals = set(v.get("large_residual_ids", ()))
    sides, confidence = [], []
    for sign, ids in zip((-1., 1.), _SIDES):
        # A far temple may project onto a nearer triangle even with a valid hit.
        if sign*yaw < -25. or not visible.issuperset(ids):
            continue
        weights = np.asarray(row["weights"])[ids]
        bad = len(residuals.intersection(ids))
        if not np.isfinite(weights).all() or np.any(weights <= 0.) or bad >= 6:
            continue
        lifted = _lift(tri, screen, neutral, np.asarray(row["xy"])[ids], sign)
        if lifted is None:
            continue
        x, y, gap = lifted
        if np.any((gap < .04) | (gap > 1.65)):
            continue
        sides.append(np.stack([x, y, gap]))
        confidence.append(1./(1.+(bad/3.)**2))
    if not sides:
        return None

    # The model removes a shared brow motion only. A strong smile or squint
    # can still move the outer arch. Prefer relaxed views whenever available.
    e = dict(zip(h.expression_names, v["expression"]))
    rest = 1./(1.+(e["brow_raise"]/.5)**4+(e["squint"]/.45)**4+(e["smile"]/.65)**4)
    quality = rest * sum(confidence) / (2.*(1.+(yaw/25.)**4))
    difference = None
    transform = row.get("transform", {})
    mirror_known = isinstance(transform.get("mirror"), bool)
    known = row.get("asymmetry_allowed", mirror_known) is True
    if "mirror" in transform and not mirror_known:
        known = False
    if known and len(sides) == 2 and abs(yaw) <= 18. and rest >= .55 and min(confidence) > .5:
        difference = sides[1] - sides[0]
    return np.average(sides, axis=0, weights=confidence), quality, difference, rest


def _combine(samples):
    """Robustly pool whole curves, keeping a session's budget independent of its size."""
    curves, weights = map(np.asarray, zip(*samples))
    center = np.median(curves, axis=0)
    # Typical tolerances for x, height and upper/lower separation, in model cm.
    scale = np.array([.22, .18, .12])[:, None]
    for _ in range(3):
        distance2 = np.mean(((curves-center)/scale)**2, axis=(1, 2))
        center = np.average(curves, axis=0, weights=weights/(1.+distance2))
    return center, weights.max()


def _paired_offset(paired):
    """Retain only differences replicated in a majority of independent sessions."""
    if len(paired) < 2:
        return 0.
    differences = np.stack([_combine(samples)[0] for samples in paired.values()])
    median = np.median(differences, axis=0)
    # Require the same sign and comparable magnitude. Suppress subpixel jitter,
    # and shrink even supported differences to limit pose and expression leakage.
    limit = np.array([.20, .26, .14])[:, None]
    agree = ((differences*np.sign(median) > .025) &
             (np.abs(differences-median) < limit/2.))
    supported = agree.sum(axis=0) > len(differences)//2
    return .35 * np.where(supported, np.clip(median, -limit, limit), 0.)


def _profile(saved):
    try:
        values=np.asarray([saved[k] for k in ("shift","width","contrast")],dtype=float)
        limits=np.array([[.047,.065,.15],[.047,.18,.67]])
        limits[0,0]*=-1.
        if (values.shape!=(3,5) or not np.isfinite(values).all() or
                (values<limits[0,:,None]).any() or (values>limits[1,:,None]).any()
                or int(saved["views"])<2):
            raise ValueError
        return values
    except (IndexError,KeyError,TypeError,ValueError,OverflowError) as exc:
        raise ValueError("眉部明暗数据与当前模型不匹配") from exc


def _ribbon(curve, sign,profile=None):
    x, mid, gap = curve
    u = np.linspace(0., 1., 49)
    X = x[0]+u*(x[-1]-x[0])
    if profile is not None:
        shift,span,_=profile
        length=x[-1]-x[0]
        mid=mid-.84*length*shift
        # The visible dark band differs from the detector's skin envelope.
        gap=.36*gap+.64*length*span/.64
    center = PchipInterpolator(x, mid)(X)
    # Detector separation describes a band of skin around the hair. Keep the
    # measured variation, with a rounded inner edge and a continuous fine tail.
    width = PchipInterpolator(x, np.clip(.64*gap, .12, .49 if profile is None else .625))(X)
    width *= PchipInterpolator([0., .08, .23, .45, .72, .92, 1.],
                               [.24, .85, .98, 1., .86, .43, .045])(u)
    lateral = np.linspace(-1., 1., 5)
    Y = center[:, None]+width[:, None]*.5*lateral
    points = np.column_stack([sign*np.repeat(X, len(lateral)), Y.ravel()])
    grid = np.arange(len(points)).reshape(Y.shape)
    a, b = grid[:-1, :-1].ravel(), grid[1:, :-1].ravel()
    faces = np.vstack([np.stack([a, b, b+1], axis=1), np.stack([a, b+1, a+1], axis=1)])
    return points, faces, np.tile(.016+.023*(1.-lateral**2), len(X))


def brows(h, beta, views, rows, *,profile=None):
    """Static, optional neutral guides. Never modify the fitted skin or camera."""
    tri = np.vstack([h.F[:, [0, 1, 2]], h.F[:, [0, 2, 3]]])
    neutral = h.deform(beta)
    groups, paired, expressive = defaultdict(list), defaultdict(list), defaultdict(list)
    for v in views:
        row = rows[v["index"]]
        sample = _measure(tri, neutral, h, beta, v, row)
        if sample is None:
            continue
        curve, quality, difference, rest = sample
        group = store.group_id(row)
        if rest < .2:
            expressive[group].append((curve, quality))
            continue
        groups[group].append((curve, quality))
        if difference is not None and group != "unknown":
            paired[group].append((difference, quality))
    # A long burst of raised brows must never outvote a relaxed reference.
    # With no relaxed view, keep the expression-neutralized symmetric estimate.
    groups = groups or expressive
    if not groups:
        return None
    base, _ = _combine([_combine(samples) for samples in groups.values()])
    offset = _paired_offset(paired)
    if any(np.any(np.diff(curve[0]) < .08) for curve in (base+offset, base-offset)):
        offset = 0.
    setting=_profile(profile) if profile is not None else None
    left, faces, height = _ribbon(base+offset, 1.,setting)
    right, _, _ = _ribbon(base-offset, -1.,setting)
    # Reproject both sides independently, including any manual sculpt under them.
    screen = np.column_stack([neutral[:, :2], 1.e6-neutral[:, 2]])
    vertices = intersect(tri, screen, neutral, np.vstack([left, right]))
    if not np.isfinite(vertices).all() or vertices[:, 2].min() < 3.5:
        return None
    vertices[:, 2] += np.tile(height, 2)
    guide={"V": vertices, "F": np.vstack([faces, faces[:, ::-1]+len(left)]).astype(np.int32),
           "views": sum(len(samples) for samples in groups.values())}
    if setting is not None:
        x=base[0]
        t=np.linspace(0.,1.,49)
        pigment=PchipInterpolator(x,setting[2])(x[0]+t*(x[-1]-x[0]))
        across=np.array([.28,.85,1.,.87,.31])
        along=np.interp(t,[0.,.1,.55,.9,1.],[.43,.97,1.,.83,.38])
        gray=1.-np.outer((.095+1.04*pigment)*along,across)
        guide["shade"]=np.tile(np.clip(gray,.215,.975).ravel(),2)
    return guide

