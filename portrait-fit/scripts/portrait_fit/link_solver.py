"""Robust, observed-only refinement of a frozen v0.3 facial snapshot.

Each side is measured in the camera of the original fit. Directions are local
to this particular skin and pose. All offsets here use model centimetres.
"""
from dataclasses import dataclass

import numpy as np

from . import link_aperture, link_basis, link_calibration, link_curve, link_guard, link_prior, mimic, motion
from .camera import project
from .evidence import pose_yaw
from .linkage import REGIONS, _empty, _peak
from .store import group_id
from .surface import visible


# Empirical landmark bindings. R/L refer to an unmirrored head. An uncertain
# mirror is allowed for this view, never as evidence about a named side.
_DRIVERS = {
    "upper": ((160,159,158,161,157), (387,386,385,388,384)),
    "lower": ((144,145,153,163,154), (373,374,380,390,381)),
    "alar": ((98,129,64,48,49,97), (327,358,294,278,279,326)),
    "malar": ((118,36,101,116), (347,266,330,345)),
    "buccal": ((205,50,187,123), (425,280,411,352)),
    "rise": ((61,78), (291,308)),
    "width": ((61,78), (291,308)),
}
_BORDERS = {"upperLip": (0,37,267), "lowerLip": (17,84,314)}
_REGION = {"upper":"eyes", "lower":"eyes", "alar":"fold", "malar":"cheek",
           "upperLip":"mouth", "lowerLip":"mouth",
           "buccal":"cheek", "rise":"mouth", "width":"mouth"}
_ROLE = dict(eyes="lid", fold="nose", cheek="cheek", mouth="lip")
_CANTHI = ((33,133), (263,362))


@dataclass
class Observation:
    base: np.ndarray
    camera: tuple
    active: np.ndarray
    target: np.ndarray
    pred: np.ndarray
    scale: float
    directions: dict
    record: dict
    reasons: dict
    supports: dict
    row: dict


def _coefficient(h, key, field, base, camera, data, confidence):
    errors, scale, active, _, pred = data
    mode, _, side = key.partition(".")
    k = int(side=="L")
    axis = 0 if mode == "width" else 1
    sign = -1. if axis == 0 and not k else 1.
    # Suppress apparent motion from a shifted eye or whole lip translation.
    ref = 0.
    if mode in ("upper","lower"):
        ends = errors[list(_CANTHI[k]),1]
        if not np.isfinite(ends).all() or np.ptp(ends) > .20:
            return None, "insufficient_points", []
        ref = ends.mean()
    if mode in ("rise","width"):
        center = errors[[0,13,14,17],axis]
        if np.isfinite(center).sum() < 2:
            return None, "insufficient_points", []
        ref = np.nanmedian(center)
    driver = _BORDERS[mode] if mode in _BORDERS else _DRIVERS[mode][k]
    use = active & np.isin(h.ids,driver)
    use &= np.isfinite(errors[h.ids]).all(1)
    # The mode can be tangent to the camera on a turned head. Estimate the
    # response at each attachment after full perspective projection.
    p = h.anchors(base)
    d = project(p+h.anchors(field),*camera)-pred
    length = np.linalg.norm(d, axis=1)
    use &= length >= max(.20, .012*scale)
    ids = h.ids[use]
    if len(ids)<2 or (mode in _BORDERS and len(ids)!=len(driver)):
        return None, "insufficient_points", []
    err = errors[ids].copy()
    raw = sign*err[:,axis]
    delta = raw-sign*ref
    floor = max(.012, .36/scale)
    if np.median(abs(raw))<floor or np.median(abs(delta))<floor:
        return 0., "weak_signal", ids.tolist()
    # A large correction at one point cannot carry the other side of the
    # commissure. Repeatedly test agreement in global and relative frames.
    direction = np.sign(np.median(raw))
    agree = (raw*direction > floor*.35) & (delta*direction > floor*.25)
    if (agree.sum()<2 or 2*agree.sum() <= len(ids)
            or (mode in _BORDERS and not agree.all())
            or np.ptp(raw[agree]) > (.19 if mode in ("upper","lower","rise","width") else .31)):
        return None, "ambiguous_direction", []
    err[:,axis] -= .48*ref
    # motion._measure removed a well-supported rigid drift and expressed
    # residuals on the local X/Y plane. Restore their pixel metric at depth.
    q = p[use].copy()
    q[:,:2] += err
    observed = project(q,*camera)-pred[use]
    response = d[use]
    a = length[use]
    along = np.sum(response*observed,axis=1)/a
    agree &= along*direction > .12
    if agree.sum()<2 or (mode in _BORDERS and not agree.all()):
        return None, "ambiguous_direction", []
    weights = np.minimum(1.,confidence[ids])*agree
    value = float(np.median(along[agree]/a[agree]))
    for _ in range(4):
        # Bounded influence also limits the effect of a bad inner corner.
        robust = np.minimum(1.,max(.55,.034*scale)/np.maximum(1.e-8,abs(along-a*value)))
        w = weights*robust
        value = float(np.sum(w*a*along)/(1.15*np.sum(w*a*a)+1.e-8))
    if value*direction<=0.:
        return None, "ambiguous_direction", []
    # Smooth saturation retains the ordering of large, repeated signals.
    return float(value/np.hypot(1.,value)), "applied", ids[agree].tolist()


def prepare(h, beta, view, row):
    """Return (observation, reason). Do not mutate the solution or observations."""
    if row.get("status")!="ok" or row.get("source") not in ("detector","detector_window"):
        return None, "ineligible_source"
    base = h.deform(beta,view["expression"]) + mimic.offset(h,view) + motion.offset(h,view)
    try:
        yaw = pose_yaw(view)
        camera = tuple(np.asarray(view[key],float) for key in ("K","R","t"))
        camera = (*camera[:2],camera[2].ravel())
        eye = -camera[1].T @ camera[2]
        if abs(yaw)>32. or abs(np.degrees(np.arctan2(eye[1],eye[2])))>32.:
            return None, "unstable_pose"
        data = motion._measure(h,base,view,row,camera)
    except (KeyError,TypeError,ValueError,IndexError,OverflowError,np.linalg.LinAlgError):
        return None, "unstable_pose"
    if data is None:
        return None, "insufficient_points"
    _,scale,active,target,pred = data
    fields = link_basis.directions(h,beta,base)
    confidence = np.asarray(row["weights"],float)
    values, reasons, supports, sensitivity = {}, {}, {}, {}
    roll_limited = False
    for key, field in fields.items():
        x, reasons[key], supports[key] = _coefficient(h,key,field,base,camera,data,confidence)
        if x and key=="upperLip":
            restricted = link_aperture.restrict_roll(h,base,camera,view,row,field,x)
            if restricted is not field:
                roll_limited = True
                fields[key] = field = restricted
                x, reasons[key], supports[key] = _coefficient(h,key,field,base,camera,data,confidence)
        if x is None:
            continue
        if x:
            # A successful neighbouring mode cannot hide a failing component.
            # Remove isolated bad signals before learning from this picture.
            mask = active & (h.roles==_ROLE[_REGION[key.partition(".")[0]]])
            baseline = np.linalg.norm(pred-target,axis=1)
            check = np.isin(h.ids,supports[key])
            for trial in (x, .45*x):
                test = base+trial*field
                gain = baseline-np.linalg.norm(project(h.anchors(test),*camera)-target,axis=1)
                if gain[mask].sum() < .002*scale or gain[check].mean() <= 0.:
                    reasons[key] = "no_improvement"
                    continue
                if not visible(h,test,*camera)[active].all():
                    reasons[key] = "guard_rejected"
                    continue
                gain = link_calibration.response(pred,target,project(h.anchors(test),*camera),mask,scale)
                if gain is not None:
                    sensitivity[key] = gain
                values[key] = trial
                reasons[key] = "applied"
                break
        else:
            values[key] = 0.
    pose = dict(zip(h.expression_names, map(float,view["expression"]),strict=True))
    record = dict(index=int(view["index"]),group=group_id(row),yaw=yaw,roll_limited=roll_limited,
                  oriented=row.get("asymmetry_allowed") is True,
                  smile=float(np.clip(pose["smile"],0.,1.)),jaw=pose["jaw_open"],
                  squint=pose["squint"],purse=pose["lip_purse"],values=values,raw_gain=sensitivity)
    return Observation(base,camera,active,target,pred,scale,fields,record,reasons,supports,row), None


def _bilateral(record):
    # A smile slope cannot learn persistent asymmetry from unlabeled selfies.
    src = record["values"]
    means = {}
    for mode in _DRIVERS:
        r, l = src.get(mode+".R"), src.get(mode+".L")
        if r is not None and l is not None and r*l>=0.:
            means[mode] = (r+l)/2.
    return dict(record,values=means)


def learn(records, exclude=None):
    return dict(smile=link_prior.learn([_bilateral(r) for r in records],exclude),
                pairs=link_prior.learn_pairs(records,exclude),
                ratios=link_prior.ratios(records,exclude),
                calibration=link_calibration.learn(records,exclude))


def _linked(record, profile):
    """One simultaneous step. No generated response can seed another region."""
    local = record["values"]
    both = _bilateral(record)
    smile = link_prior.adjust(profile.get("smile",{}),both)
    paired = link_prior.couple(profile.get("pairs",{}),record)
    balanced = link_prior.balance(profile.get("ratios",{}),record)
    personal = link_calibration.gains(profile.get("calibration",{}),record)
    observed = record.get("raw_gain",{})
    values, prior, edges, baseline = {}, {}, [], {}
    # Couple only changes supported along BOTH projected directions. Do not
    # pull two tissue amplitudes towards an arbitrary equality.
    for side in (".R",".L"):
        for a,b in link_prior._EDGES:
            x,y = a+side,b+side
            if (local.get(x,0.)*local.get(y,0.)>0.
                    and (observed.get(x,1.)-1.)*(observed.get(y,1.)-1.)>0.):
                edges.append((x,y))
    for key,x in local.items():
        if not x:
            continue
        mode = key.split(".")[0]
        neighbours = [observed[b if a==key else a] for a,b in edges if key in (a,b)]
        if neighbours:
            strength = min(abs(observed[key]-1.),abs(float(np.median(neighbours))-1.))
            step = min(.20,.24*strength)
            x *= (1.+step if observed[key]>1. else 1.-step)
        gains = []
        if paired[key] != local[key]:
            gains.append(paired[key]/local[key])
        elif balanced[key] != local[key]:
            gains.append(balanced[key]/local[key])
        avg = both["values"].get(mode)
        if avg and smile[mode] != avg:
            gains.append(smile[mode]/avg)
        gain = float(np.mean(gains)) if gains and not min(gains)<1.<max(gains) else 1.
        fitted = local[key]*personal.get(key,1.)
        proposed = (fitted if key in personal else x)*gain
        # Cap amplitude by current visual support and a hard physical budget.
        obs = observed.get(key)
        if obs is not None and proposed/local[key]>1.:
            proposed = local[key]*min(proposed/local[key],max(1.,obs))
        baseline[key] = x
        values[key] = float(np.clip(proposed,-1.48,1.48))
    if record.get("oriented") is not True:
        gains = {k:values[k]/x for k,x in baseline.items()}
        link_calibration.shared_steps(local,gains)
        values = {k:x*gains.get(k,1.) for k,x in baseline.items()}
    for key,x in baseline.items():
        if abs(values[key]-x)>1.e-8:
            prior[key] = values[key]-x
    return values, prior, edges


def _quality(h, obs, delta):
    pred = project(h.anchors(obs.base+delta),*obs.camera)
    return np.linalg.norm(pred-obs.target,axis=1)


def _reason(obs, names):
    for s in ("guard_rejected","no_improvement","ambiguous_direction","weak_signal","insufficient_points"):
        if any(obs.reasons[n]==s for n in names):
            return s
    return "no_support"


def _assemble(h, beta, view, obs, record, profile, independent):
    if independent:
        values = {k:x for k,x in record["values"].items() if x}
        prior, edges = {}, []
    else:
        values, prior, edges = _linked(record,profile)
    report = _empty(view["index"],"no_support")
    report.update(coefficients={},supports=obs.supports,measured=obs.record["values"],
                  roll_limited=bool(obs.record.get("roll_limited")),
                  mode_reasons=obs.reasons,
                  joint_edges=[],prior_delta={})
    parts = {}
    total = np.zeros_like(h.V)
    err0 = err = np.linalg.norm(obs.pred-obs.target,axis=1)
    masks = {r:obs.active & (h.roles==_ROLE[r]) for r in REGIONS}
    for region in REGIONS:
        names = [key for key in obs.directions if _REGION[key.split(".")[0]]==region]
        chosen = [k for k in names if k in values]
        note = report["regions"][region]
        if not chosen:
            note["reason"] = _reason(obs,names)
            continue
        field = sum(values[k]*obs.directions[k] for k in chosen)
        use = masks[region]
        note["reason"] = "weak_signal"
        for amount in (1.,.70,.45,.25):
            d = amount*field
            if _peak(d)<.009:
                break
            trial = total+d
            after = _quality(h,obs,trial)
            # Neither a lost attachment nor another region can pay for the gain.
            if (after[use].mean() >= err[use].mean()-1.e-5
                    or after[use].mean() >= err0[use].mean()
                    or after[obs.active].mean() >= err[obs.active].mean()
                    or any(after[masks[r]].mean()>err0[masks[r]].mean()
                           for r in parts)):
                note["reason"] = "no_improvement"
                continue
            if (not link_guard.step(h,beta,view,trial)
                    or not visible(h,obs.base+trial,*obs.camera)[obs.active].all()
                    or not link_guard.safe(h,beta,view,{**parts,region:d})):
                note["reason"] = "guard_rejected"
                continue
            parts[region],total,err = d,trial,after
            note.update(applied=True,reason="applied",peak_mm=10.*_peak(d),factor=amount)
            for key in chosen:
                report["coefficients"][key] = values[key]*amount
                if key in prior:
                    report["prior_delta"][key] = prior[key]*amount
            break
    if parts:
        report["reason"] = "applied"
        report["prior_used"] = bool(report["prior_delta"])
        report["joint_edges"] = [list(e) for e in edges if all(k in report["coefficients"] for k in e)]
        for r in parts:
            u = masks[r]
            report["regions"][r].update(points=int(u.sum()),before_px=float(err0[u].mean()),
                                         after_px=float(err[u].mean()))
    return parts, report


def _curve(h,beta,view,obs,parts,report):
    """Resolve a remaining midline bend only on the fully retained snapshot."""
    total = sum(parts.values(),np.zeros_like(h.V))
    result = link_aperture.contact(h,beta,view,obs,parts)
    if result is None:
        result = link_curve.solve(h,obs.base+total,obs.camera,obs.active,view,obs.row)
    if result is None:
        result = link_aperture.solve(h,beta,view,obs,parts)
    if result is None:
        return
    correction,detail = result
    candidate = {**parts,"mouth":parts.get("mouth",0.)+correction}
    delta = total+correction
    lip = obs.active & (h.roles=="lip")
    old = np.linalg.norm(obs.pred-obs.target,axis=1)
    before = _quality(h,obs,total)
    after = _quality(h,obs,delta)
    if (after[lip].mean()>=min(old[lip].mean(),before[lip].mean())
            or after[obs.active].mean()>=before[obs.active].mean()
            or not visible(h,obs.base+delta,*obs.camera)[obs.active].all()
            or not link_guard.safe(h,beta,view,candidate)):
        return
    parts.update(candidate)
    report["reason"] = "applied"
    report["regions"]["mouth"].update(applied=True,reason="applied",curve=detail,
        peak_mm=10.*_peak(parts["mouth"]),points=int(lip.sum()),before_px=float(old[lip].mean()),
        after_px=float(after[lip].mean()))


def _run(h, beta, view, obs, profile, independent):
    """A rejected zone loses all of its outgoing influence. Never refit the camera."""
    record = obs.record
    failed = {}
    # Every repeat eliminates at least one whole region. In particular, a
    # dropped cheek can no longer raise a lid on a later pass.
    for _ in range(len(REGIONS)+1):
        fields, report = _assemble(h,beta,view,obs,record,profile,independent)
        active = {_REGION[k.partition(".")[0]] for k,v in record["values"].items() if v}
        lost = active - fields.keys()
        if not lost or independent:
            report["regions"].update(failed)
            _curve(h,beta,view,obs,fields,report)
            return fields, report
        for region in sorted(lost):
            failed[region] = report["regions"][region]
        record = dict(record,values={k:v for k,v in record["values"].items()
                                     if _REGION[k.partition(".")[0]] not in lost})
    raise RuntimeError("区域回退未收敛")


def learnable(obs, reference):
    """Do not learn from rejected or backtracked modes. Keep real zeros."""
    _,note = reference
    record = obs.record
    allowed = set()
    for k,x in record["values"].items():
        r = note["regions"][_REGION[k.partition(".")[0]]]
        if (k in note["coefficients"] and r.get("factor")==1.) or (
                x==0. and r["reason"] not in ("guard_rejected","no_improvement")):
            allowed.add(k)
    return dict(record,**{key:{k:x for k,x in record[key].items() if k in allowed}
                          for key in ("values","raw_gain")})


def _better(h,obs,old,new):
    """Use the actual accepted fallback, including its guard step sizes."""
    before,after = old[0],new[0]
    if not set(before)<=set(after):
        return False
    a = _quality(h,obs,sum(before.values(),np.zeros_like(h.V)))
    b = _quality(h,obs,sum(after.values(),np.zeros_like(h.V)))
    if not b[obs.active].mean()<a[obs.active].mean()-1.e-7:
        return False
    for role in _ROLE.values():
        use = obs.active & (h.roles==role)
        if use.any() and b[use].mean()>a[use].mean()+1.e-6:
            return False
    return True


def _choose(h,beta,view,obs,profile,*,independent=False,reference=None):
    """Compare feasible actions. The camera, active points and old pose stay fixed."""
    if independent:
        return _run(h,beta,view,obs,{},True)
    if reference is None:
        reference = _run(h,beta,view,obs,{},True)
        if _linked(obs.record,{})[2]:
            together = _run(h,beta,view,obs,{},False)
            if _better(h,obs,reference,together):
                reference = together
    if not profile or not _linked(obs.record,profile)[1]:
        return reference
    new = _run(h,beta,view,obs,profile,False)
    if not new[1]["prior_used"] or not _better(h,obs,reference,new):
        return reference
    old = reference[1]["coefficients"]
    current = new[1]["coefficients"]
    net = {k:v-old.get(k,0.) for k,v in current.items() if abs(v-old.get(k,0.))>1.e-8}
    if not net:
        return reference
    new[1]["prior_delta"] = net
    return new


def finish(h,beta,view,obs,profile,*,independent=False,reference=None):
    """Link accepted patches along the same skin once, after all fallbacks."""
    from . import link_skin
    fields,note = _choose(h,beta,view,obs,profile,independent=independent,reference=reference)
    if independent or not fields or "transition" in note:
        return fields,note
    trial = link_skin.adjust(h,obs.base,fields,note["coefficients"])
    if trial is not None:
        proposed,detail = trial
        if (visible(h,obs.base+sum(proposed.values()),*obs.camera)[obs.active].all()
                and link_guard.safe(h,beta,view,proposed)):
            fields = proposed
            note["transition"] = detail
            for k,d in fields.items():
                note["regions"][k]["peak_mm"] = 10.*_peak(d)
    return fields,note
