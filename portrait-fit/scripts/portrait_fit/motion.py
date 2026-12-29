"""Reversible, photo-local soft tissue residuals on a fitted head (model cm).

The caller has already composed the neutral surface and any eyelid/lip pose
into h.V. These fields are estimated after the expression basis, never shared
between photos. A single view supplies no independent cheek depth.
"""
import numpy as np
from scipy.sparse import csr_matrix

from .camera import project
from .detail_guard import _LIDS, safe_step
from .evidence import pose_yaw
from .mimic import _band
from .surface import visible


_MOUTH = (61, 291, 78, 308)
_CHEEKS = ((36, 101, 118, 50, 116), (266, 330, 347, 280, 345))
_EYES = ((33, 133), (362, 263))
_LOWER = ((144, 145, 153), (380, 374, 373))
_MAX = .20


def offset(h, view):
    """Decode only this layer. Missing motion is the identity operation."""
    result = np.zeros_like(h.V)
    layer = view.get("motion")
    if layer is None:
        return result
    try:
        indices = np.asarray(layer["indices"])
        values = np.asarray(layer["offsets"], dtype=float)
        if (layer["schema"] != "motion-1" or layer["topology"] != h.fingerprint
                or indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
                or indices.min() < 0 or indices.max() >= len(result)
                or not np.all(indices[1:] > indices[:-1])
                or values.shape != (len(indices), 3) or not np.isfinite(values).all()
                or np.max(np.linalg.norm(values, axis=1)) > _MAX + 1.e-8):
            raise ValueError
        result[indices] = values
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
        raise ValueError("逐照软组织修正与当前头模不相容") from exc
    return result


def _measure(h, v, view, row, camera):
    """Resolve residuals in local head axes, rejecting grazing projections."""
    K, R, t = camera
    xy, weights = np.asarray(row["xy"], float), np.asarray(row["weights"], float)
    if xy.shape != (478, 2) or weights.shape != (478,):
        return None
    p = h.anchors(v)
    pred = project(p, K, R, t)
    target = xy[h.ids]
    active = (np.isin(h.ids, view.get("used_ids", ()))
              & ~np.isin(h.ids, view.get("large_residual_ids", ()))
              & np.isfinite(weights[h.ids]) & (weights[h.ids] >= .2)
              & np.isfinite(target).all(axis=1)
              & (target >= -.5).all(axis=1)
              & (target < [row["width"] - .5, row["height"] - .5]).all(axis=1)
              & visible(h, v, K, R, t))
    c = p @ R.T + t
    j = (R[:2] - c[:, :2, None] / c[:, 2, None, None] * R[2])
    j = (j * K.diagonal()[None, :2, None] / c[:, 2, None, None])[:, :, :2]
    scales = np.linalg.svd(j, compute_uv=False)[:, 1]
    active &= scales >= 8.
    # A uniform image shift, roll or magnification can mimic a wider mouth.
    # Subtract it only when it explains most of the stable anchors' error.
    stable = active & np.isin(h.roles, ("corner", "bridge", "forehead"))
    if stable.sum() < 6 or (stable & (h.roles == "corner")).sum() < 3:
        return None
    q = pred - pred[stable].mean(axis=0)
    residual = target - pred
    design = np.stack((q, q[:, ::-1] * [-1., 1.]), axis=2)
    rigid = residual[stable].mean(axis=0)
    b = residual[stable] - rigid
    x = np.linalg.lstsq(design[stable].reshape(-1, 2), b.ravel(), rcond=None)[0]
    if np.linalg.norm(b - design[stable] @ x) < .48 * np.linalg.norm(residual[stable]):
        residual = residual - design @ x - rigid
    # Each 2D observation gives just two components. Freeze the depth and
    # use the pinhole derivative at the actual depth of that landmark.
    err = np.full((478, 2), np.nan)
    err[h.ids[active]] = np.linalg.solve(j[active], residual[active, :, None])[:, :, 0]
    err[np.linalg.norm(err, axis=1) > .52] = np.nan
    return err, float(np.median(scales[stable])), active, target, pred


def _stretch(err, scale):
    # Outer and inner commissures must show the same sign on both sides.
    # Test each against the lip centre as well, to catch unilateral mistakes.
    x = err[[*_MOUTH, 13, 14], 0]
    if not np.isfinite(x).all():
        return None
    sides = (x[:4] - x[4:].mean()) * [-1., 1., -1., 1.]
    pair = sides.reshape(2, 2).mean(axis=1)
    amount = float(pair.mean())
    weaker = np.min(sides.reshape(2, 2).mean(axis=0) * np.sign(amount))
    if (abs(amount) < max(.034, .62 / scale) or abs(amount) > .36
            or weaker < max(.018, .32 / scale, .25 * abs(amount))
            or np.min(sides * np.sign(amount)) <= 0.
            or np.ptp(pair) > min(.095, abs(amount))
            or np.max(abs(sides - amount)) > .14):
        return None
    return dict(ids=list(_MOUTH), measured_cm=amount, pair_cm=pair.tolist())


def _lift(err, scale, smile):
    """Require bilateral cheek evidence. Lid narrowing alone is ambiguous."""
    sides, lids, ids = [], [], []
    weak = False
    for cheek, eye, lower in zip(_CHEEKS, _EYES, _LOWER):
        canthi = err[list(eye), 1]
        if not np.isfinite(canthi).all() or np.ptp(canthi) > .20:
            return None, None
        y = err[list(cheek), 1] - canthi.mean()
        valid = np.isfinite(y)
        if valid.sum() < 3:
            return None, None
        # With only two agreeing cheek points, also require a fitted smile
        # and independent bilateral support along the lower eyelids.
        # Avoid moving cheek tissue just because a single remote point rises.
        good = y > max(.042, .68 / scale)
        if good.sum() < (2 if smile > .18 else 3) or not good[:3].any():
            return None, None
        weak |= good.sum() < 3
        if np.median(y[valid]) <= 0. or np.ptp(y[good]) > .24:
            return None, None
        ids.extend(np.asarray(cheek)[good].tolist())
        sides.append(float(np.median(y[good])))
        # The lid is measured independently relative to the canthal line.
        z = err[list(lower), 1] - np.interp([.25, .5, .75], [0., 1.], canthi)
        if np.isfinite(z).all() and np.ptp(z) < .12 and np.min(z) > -.01:
            lids.append(float(np.median(z)))
    if np.ptp(sides) > .13 or max(sides) > .37:
        return None, None
    lift = dict(ids=ids, measured_cm=float(np.mean(sides)), sides_cm=sides)
    if len(lids) != 2 or min(lids) < max(.025, .48 / scale) or max(lids) > .18:
        return (None if weak else lift), None
    return lift, dict(ids=list(_LOWER[0] + _LOWER[1]),
                      measured_cm=float(np.mean(lids)), sides_cm=lids)


def _field(h, beta, v, graph, name, ids, amount):
    """Use surface distance so the field cannot jump across a facial slit."""
    d = np.zeros_like(v)
    if name == "lower_lids":
        for (upper, lower), center in zip(_LIDS, h.eye_centers(beta)):
            u = (v[:, 0] - v[upper[0], 0]) / (v[upper[-1], 0] - v[upper[0], 0])
            taper = np.clip(4. * u * (1. - u), 0., 1.) ** 1.5
            dy = amount * taper * _band(graph, lower[2:-2], 1.36)
            dy[upper] = 0.
            # Follow the eye sphere in the Y/Z plane near the exposed rim.
            radial = v - center
            change = (2. * radial[:, 1] + dy) * dy
            z = radial[:, 2]
            denom = np.maximum(.8, z + np.sqrt(np.maximum(0., z*z - change)))
            d[:, 1] += dy
            d[:, 2] -= np.clip((z - .22) / .8, 0., 1.) * change / denom
        return d
    seeds = h.tri[np.isin(h.ids, ids)[:, None] & (h.bary > .001)]
    if name == "mouth":
        w = _band(graph, seeds, 2.38)
        d[:, 0] = amount * w * np.clip(v[:, 0] / 1.65, -1., 1.)
    else:
        w = _band(graph, seeds, 2.20)
        # A broad cheek lift must not implicitly narrow the eye or open lips.
        rim = [i for pair in _LIDS for line in pair for i in line]
        w *= 1. - _band(graph, rim, 1.45)
        w[h.tri[np.isin(h.roles, ("lip", "nose", "lid", "corner"))]] = 0.
        d[:, 1] = amount * w
    return d


def estimate(h, beta, view, row):
    """Return a bounded sparse layer or None for an unsupported photo."""
    if row.get("status") != "ok" or row.get("source") not in ("detector", "detector_window"):
        return None
    try:
        camera = [np.asarray(view[k], float) for k in ("K", "R", "t")]
        camera[2] = camera[2].ravel()
        if abs(pose_yaw(view)) > 32:
            return None
        v = h.deform(beta, view["expression"])
        data = _measure(h, v, view, row, camera)
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, np.linalg.LinAlgError):
        return None
    if data is None:
        return None
    err, scale, active, target, pred = data
    mouth = _stretch(err, scale)
    cheeks, lids = _lift(err, scale, view["expression"][h.expression_names.index("smile")])
    if not mouth and not cheeks:
        return None
    a, b = h.F.ravel(), np.roll(h.F, -1, axis=1).ravel()
    graph = csr_matrix((np.linalg.norm(v[a] - v[b], axis=1), (a, b)), shape=(len(v), len(v)))
    total, signals = np.zeros_like(v), {}
    for name, evidence, role, gain, cap in (
            ("mouth", mouth, "lip", .82, .17),
            ("cheeks", cheeks, "cheek", .65, .15),
            ("lower_lids", lids, "lid", .64, .06)):
        if not evidence or (name == "lower_lids" and "cheeks" not in signals):
            continue
        if name == "lower_lids":
            cap = min(cap, signals["cheeks"]["applied_cm"] * .50)
        amount = float(np.clip(gain * evidence["measured_cm"], -cap, cap))
        region = active & (h.roles == role)
        before = np.linalg.norm(pred[region] - target[region], axis=1).mean()
        for strength in (1., .70, .45, .25):
            step = amount * strength
            if abs(step) < .012:
                break
            part = _field(h, beta, v, graph, name, evidence["ids"], step)
            part[np.linalg.norm(part, axis=1) < 1.e-5] = 0.
            delta = total + part
            if np.max(np.linalg.norm(delta, axis=1)) > _MAX:
                continue
            candidate = project(h.anchors(v + delta), *camera)
            after = np.linalg.norm(candidate[region] - target[region], axis=1).mean()
            if after >= before or not safe_step(h, beta, delta, [view["expression"]]):
                continue
            if not visible(h, v + delta, *camera)[region].all():
                continue
            signals[name] = dict(evidence, applied_cm=step, before_px=float(before), after_px=float(after))
            total, pred = delta, candidate
            break
    if not signals:
        return None
    indices = np.flatnonzero(np.any(total != 0., axis=1))
    return dict(schema="motion-1", topology=h.fingerprint, indices=indices.tolist(),
                offsets=total[indices].tolist(), signals=signals)


def _tension(h, view, row):
    """A bilateral smile cue needs both commissures and two lip centres.

    Use the eye line to remove roll. A sufficiently strong *observed* turn at
    the corners is necessary even if the coarse smile coefficient is high.
    Never infer tissue from the luminance or the apparent age of a face.
    """
    if (row.get("status")!="ok" or row.get("source") not in ("detector","detector_window")
            or abs(pose_yaw(view))>29.):
        return None
    fit=float(view["expression"][h.expression_names.index("smile")])
    if fit<.2:
        from . import mimic
        if "corners" not in (view.get("pose") or {}).get("areas",()):
            return None
        prior=h.anchors(mimic.offset(h,view))
        if np.min(prior[np.isin(h.ids,(61,291,78,308)),1])<=0.:
            return None
    required=[33,263,129,358,205,425,61,291,78,308,0,17,13,14]
    weights=np.asarray(row["weights"])
    points=np.asarray(row["xy"],float)
    if (weights.shape!=(478,) or points.shape!=(478,2) or not np.all(weights[required]>.1)
            or not set(required)<=set(view.get("used_ids",()))
            or not np.isfinite(points[required]).all()
            or (points[required]<-.5).any()
            or (points[required]>=[row["width"]-.5,row["height"]-.5]).any()):
        return None
    # A low-confidence inner mouth centre can occur in a wide open smile.
    # Require agreement with the outer lip arc in all cases.
    if set(view.get("large_residual_ids",())) & set(required[:-2]):
        return None
    axis=points[263]-points[33]
    span=np.linalg.norm(axis)
    if span<92.:
        return None
    up=axis[::-1]*[1.,-1.]/span
    sides=points[list(_MOUTH)]
    b=(sides-points[[0,17]].mean(0))@up/span
    if set(view.get("large_residual_ids",())) & {13,14}:
        # The centre of an open mouth can be an unreliable attachment.
        # Keep only unequivocal bilateral lifts at the outer lip arc.
        if fit<.65 or np.min(b)<.045:
            return None
        a=b-.017
    else:
        a=(sides-points[[13,14]].mean(0))@up/span
    if (np.min(a)<.009 or np.min(b)<.013 or np.ptp(a)>.043 or np.ptp(b)>.05
            or max(a)>.128 or max(b)>.158
            or max(abs(a[:2]-a[2:]))>.023 or max(abs(b[:2]-b[2:]))>.023):
        return None
    strength=np.clip(12.*np.mean(a)+3.*np.mean(b)+.24*max(0.,fit),0.,1.)
    return float(strength)


def _transition_field(h):
    """A broad lateral support and a softer medial roll on the skin surface.

    These symmetric paths are vertices on the exterior of mh-head-01.
    The prior is confined below the nasal wing and outside the lip seam.
    """
    from .head import load_head
    base=load_head()
    if base.fingerprint!=h.fingerprint:
        raise ValueError("软组织分区损坏或与当前底模不兼容")
    i,j=base.F.ravel(),np.roll(base.F,-1,axis=1).ravel()
    graph=csr_matrix((np.linalg.norm(base.V[i]-base.V[j],axis=1),(i,j)),
                     shape=(len(base.V),len(base.V)))
    smooth=csr_matrix((1./np.bincount(i)[i],(i,j)),shape=graph.shape)
    cheek=_band(graph,[1478,1732,1551,1558,3593,3835,3664,3671],2.35)
    inflection=_band(graph,[1556,1485,1740,376,3669,3599,3843,2561],1.08)
    margin=h.tri[np.isin(h.roles, ("lip","nose","lid","corner","bridge"))].ravel()
    mask=1.-_band(graph,margin,.85)
    z=(.141*cheek-.114*inflection)*mask
    z=(.80*z+.20*(smooth@z))*mask
    z[np.abs(z)<.0002]=0.
    field=np.zeros_like(h.V)
    field[:,2]=z
    return field


def transition(h,beta,view,row,prior):
    """Complete a static pose by a bounded artistic prior, kept out of neutral."""
    strength=_tension(h,view,row)
    if not strength:
        return prior
    from . import tissue_guard
    d=offset(h,dict(motion=prior))
    field=_transition_field(h)
    camera=[np.asarray(view[k],float) for k in ("K","R","t")]
    v=h.deform(beta,view["expression"])+d
    valid=set(view.get("used_ids",()))-set(view.get("large_residual_ids",()))
    xy=np.asarray(row["xy"],float)[h.ids]
    active=(np.isin(h.ids,list(valid)) & (np.asarray(row["weights"])[h.ids]>.1)
            & np.isfinite(xy).all(1) & (xy>=-.5).all(1)
            & (xy<[row["width"]-.5,row["height"]-.5]).all(1) & visible(h,v,*camera))
    known=set(h.ids[active].tolist())
    pairs=[pair for pair in ((36,266),(205,425),(187,411)) if set(pair)<=known]
    if len(pairs)<2 or (205,425) not in pairs:
        return prior
    ok=np.isin(h.ids,np.asarray(pairs).ravel())
    before=project(h.anchors(v),*camera)[ok]
    measured=np.asarray(row["xy"])[h.ids[ok]]
    limit=np.linalg.norm(np.asarray(row["xy"])[263]-np.asarray(row["xy"])[33])*.0016
    for level in (strength,.7*strength,.42*strength):
        action=d+level*field
        if (np.max(np.linalg.norm(action,axis=1))>_MAX
                or not tissue_guard.safe_step(h,beta,action,[view["expression"]])):
            continue
        after=project(h.anchors(v+level*field),*camera)[ok]
        gain=np.linalg.norm(measured-before,axis=1)-np.linalg.norm(measured-after,axis=1)
        if (np.mean(gain)<-limit*.45 or np.min(gain)<-limit
                or not visible(h,v+level*field,*camera)[ok].all()):
            continue
        signals=dict((prior or {}).get("signals",{}))
        signals["transition"]=dict(kind="pose_prior",strength=level,applied_cm=float(np.max(abs(field))*level))
        ids=np.flatnonzero(np.any(action!=0.,axis=1))
        return dict(schema="motion-1",topology=h.fingerprint,signals=signals,indices=ids.tolist(),
                    offsets=action[ids].tolist())
    return prior
