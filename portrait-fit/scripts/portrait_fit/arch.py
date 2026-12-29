"""Estimate one symmetric width change from the visible preauricular contour.

The head already includes the accepted detail layer. All distances here are
in model cm. Each trial is reprojected, including the changing outline.
"""

import numpy as np

from . import detail
from .camera import project
from .detail_guard import safe_step
from .surface import _screen, _topology, clear_rays


_IDS = (234, 454, 93, 323)
_SIDE = np.array([-1., 1., -1., 1.])
_STEPS = np.arange(-4, 5) * .025
_BASE = len(_STEPS)//2


def _ramp(x):
    u = np.clip(x, 0., 1.)
    return u*u*(3.-2.*u)


def _field(h):
    # Compact support on the lateral skin. Fade to zero before the ear folds,
    # front of the cheek, temple and the lower cheek/jaw transition.
    x, y, z = h.V.T
    w = _ramp((abs(x)-5.65)/.95) * _ramp((z-.15)/.95) * _ramp((4.55-z)/1.55)
    w *= _ramp((y+3.70)/1.25) * _ramp((.12-y)/1.52)
    return np.sign(x)*w


def _section(screen, triangles, edges, target, axis, scale, size, neighbors):
    """Horizontal image sections in the head's roll frame, at observed heights.

    Intersect all anterior cheek triangle edges at each height. The outermost
    intersection is the envelope of the projected skin in this band. Reject
    it if hidden, including by triangles outside the band.
    """
    down = np.array([-axis[1], axis[0]])
    a, b = screen[edges].transpose(1, 0, 2)
    u = a[:, :2] @ down
    span = (b[:, :2]-a[:, :2]) @ down
    contacts, contour = [], []
    for xy, sign in zip(target, _SIDE):
        t = (xy@down-u)/np.where(abs(span) > 1.e-8, span, np.nan)
        ids = np.flatnonzero((t >= 0.) & (t <= 1.))
        if not len(ids):
            return None
        f = t[ids]
        uv = a[ids, :2] + f[:, None]*(b[ids, :2]-a[ids, :2])
        i = np.argmax(sign*(uv@axis))
        j = ids[i]
        depth = 1./((1.-f[i])/a[j, 2]+f[i]/b[j, 2])
        contacts.append([*uv[i], depth])
        # An artificial cut edge of the band can be visible without being
        # a silhouette. Adjacent projected faces must change orientation.
        q,r,s=screen[triangles[neighbors[j]]].transpose(1,0,2)
        area=(r[:,0]-q[:,0])*(s[:,1]-q[:,1])-(r[:,1]-q[:,1])*(s[:,0]-q[:,0])
        contour.append(bool(area[0]*area[1]<=0.))
    points = np.array(contacts)
    if ((points[:, :2] < -.5).any() or (points[:, :2] >= size-.5).any()
            or not clear_rays(screen, triangles, points, tolerance=.045).all()):
        return None
    return _SIDE*((target-points[:, :2])@axis)/scale, np.array(contour)


def _samples(h, rows, beta, views, field):
    triangles, edges, neighbors = _topology(h.F.astype(np.int32, copy=False).tobytes(), len(h.V))
    x, y, z = h.V[edges].transpose(2, 0, 1)
    band = (abs(x) > 5.45) & (z > 0.) & (z < 5.) & (y > -4.6) & (y < .85)
    edges, neighbors = edges[band.all(axis=1)],neighbors[band.all(axis=1)]
    ids = np.array([np.flatnonzero(h.ids == k)[0] for k in _IDS])
    by_index = {view["index"]: view for view in views}
    for frame in detail._frames(h, rows, beta, views):
        e = frame["exp"]
        if (frame["group"] == "unknown" or abs(frame["yaw"]) > 16. or frame["scale"] < 10. or
                abs(e["smile"]) > .42 or e["jaw_open"] > .28 or abs(e["squint"]) > .38):
            continue
        view = by_index[frame["index"]]
        row = rows[frame["index"]]
        size = np.array([row["width"], row["height"]])
        used = set(view.get("used_ids", ())) - set(view.get("large_residual_ids", ()))
        target = np.asarray(row["xy"], float)[h.ids[ids]]
        if (not used.issuperset(_IDS) or not np.all(np.asarray(row["weights"])[h.ids[ids]] > 0)
                or not np.isfinite(target).all() or (target < 1.).any()
                or (target >= size-1.).any()):
            continue
        k, r, t = (np.asarray(view[key], float) for key in ("K", "R", "t"))
        eye = -r.T @ t.ravel()
        if abs(np.arctan2(eye[1], np.hypot(eye[0], eye[2]))) > np.deg2rad(18.):
            continue
        v = h.deform(beta, view["expression"])
        ref = project(h.anchors(v)[ids], k, r, t)
        axis = (ref[1::2]-ref[::2]).mean(axis=0)
        if np.linalg.norm(axis) < 96.:
            continue
        axis /= np.linalg.norm(axis)
        down = np.array([-axis[1], axis[0]])
        scale = frame["scale"]
        if (np.max(abs((target-ref)@down)) > .9*scale or
                np.min((target[2:]-target[:2])@down) < .35*scale):
            continue
        # The outer cheek cannot serve as its own camera-scale reference.
        mask = np.isin(h.roles, ("outline", "cheek"))
        if (frame["keep"] & np.isin(h.roles, ("corner", "bridge", "forehead"))).sum() < 7:
            continue
        drift = (frame["res"]-detail._stabilize(h, frame, mask))[ids]@axis * _SIDE
        result = _section(_screen(v, k, r, t), triangles, edges, target, axis, scale, size, neighbors)
        if result is None:
            continue
        base, known = result
        if not known.any() or np.max(abs(base[known])) > .42:
            continue
        base[~known]=0.
        drift[~known]=0.
        trials = np.full((len(_STEPS), 4), np.inf)
        trials[_BASE] = base
        for i, step in enumerate(_STEPS):
            if not step:
                continue
            candidate = v.copy()
            candidate[:, 0] += step*field
            traced = _section(_screen(candidate, k, r, t), triangles, edges, target, axis, scale, size, neighbors)
            if traced is not None and traced[1][known].all():
                trials[i] = np.where(known,traced[0],0.)
        yield frame["group"], trials, drift, known


def propose(h, rows, beta, views):
    """Return a new X-only displacement and evidence, without changing h."""
    zero = np.zeros_like(h.V)
    field = _field(h)
    samples = list(_samples(h, rows, beta, views, field))
    groups = sorted({s[0] for s in samples})
    info = dict(reason="weak_support", views=len(samples), groups=len(groups),
                depth=False, asymmetry=False)
    if len(groups) < 2:
        return zero, info
    # A burst has the influence of one capture. A missing contact makes that
    # trial ineligible, never a lower score. Penalize displacement toward zero.
    known = np.array([s[3] for s in samples])
    raw = np.array([s[1] for s in samples])
    corrected = raw - np.array([s[2] for s in samples])[:, None, :]
    masks = [np.array([s[0] == g for s in samples]) for g in groups]
    support = np.array([np.any(known[m],axis=0) for m in masks])
    info["genuine_contacts"]=int(known.sum())
    if np.min(support.sum(0))<2:
        return zero, dict(info,reason="weak_support")
    costs = np.array([np.mean(abs(corrected[m]), axis=0) for m in masks])
    loss = costs.mean(axis=2)
    if np.isfinite(loss).all(axis=0).sum() == 1:
        return zero, dict(info, reason="visibility")
    penalty = .12*abs(_STEPS)
    best = int(np.argmin(loss.mean(axis=0)+penalty))
    if best == _BASE:
        return zero, dict(info, reason="little_signal")
    hits = 0
    for i in range(len(groups)):
        trial = np.argmin(np.delete(loss, i, axis=0).mean(axis=0)+penalty)
        if loss[i, trial] < loss[i, _BASE]-.004:
            hits += 1
    info["folds"] = [hits, len(groups)]
    # Improvement must extend to both sides and both heights. A unilateral
    # hairline error or a changed jaw alone cannot license an arch adjustment.
    gain = costs[:, _BASE]-costs[:, best]
    bilateral = gain.reshape(len(groups), 2, 2).mean(axis=1) > .002
    if (hits < max(2, len(groups)//2+1) or np.min(bilateral.sum(0)) < 2
            or np.min(gain.mean(axis=0)) < .004):
        return zero, dict(info, reason="inconsistent")
    before, after = abs(raw[:, _BASE]), abs(raw[:, best])
    a, b = [float(np.mean([np.mean(err[m][known[m]]) for m in masks])) for err in (before, after)]
    p, q = [float(np.percentile(err[known], 90)) for err in (before, after)]
    if b > a-.006 or q > p+.01:
        return zero, dict(info, reason="regression")
    delta = zero.copy()
    delta[:, 0] = field*_STEPS[best]
    if not safe_step(h, beta, delta, [v["expression"] for v in views]):
        return zero, dict(info, reason="geometry")
    return delta, dict(info, reason="accepted", max_mm=float(np.max(abs(delta))*10),
                       score=dict(points=int(known.sum()), mean_mm=[a*10, b*10],
                                  p90_mm=[p*10, q*10]))
