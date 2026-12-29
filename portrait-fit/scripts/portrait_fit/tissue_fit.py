"""Constrained, group-balanced fit of a few independent soft surface patches.

All coordinates and displacement limits are model centimetres. Image positions
are weak shape evidence. The first stage has already explained face scale,
the jaw, camera and expressions. Nothing in this module changes those values.
"""
from collections import Counter
from dataclasses import replace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .head import load_head
from .camera import project

from . import detail, mimic, tissue_basis


# These are low-weight correspondences to the *surface*, not observations of
# fat compartment boundaries. 118 and 36 are especially sensitive to template
# placement. Neither a single pair nor a single side is sufficient.
_PAIRS = {
    "malar": ((101,330,1.), (50,280,.85), (118,347,.23), (116,345,.22)),
    "buccal": ((205,425,1.), (187,411,.74), (36,266,.42)),
    "chin_pad": ((199,199,1.), (200,200,.67), (175,175,.55)),
}
_CAP = {"malar": .155, "buccal": .145, "chin_pad": .09}


def _residual(h, f):
    """Remove residual screen similarity estimated off the test region.

    The estimation on corners, bridge and forehead never uses cheek, chin,
    silhouette or mobile mouth points. Subtract a bounded expression error
    inferred from *other* sites, rather than regressing away the target patch.
    """
    mask = np.isin(h.roles, ("cheek","chin","outline"))
    stable = np.isin(h.roles, ("corner","forehead","bridge")) & f["keep"]
    if stable.sum() < 7 or np.sum(stable & (h.roles=="corner")) < 2:
        return None
    b = detail._stabilize(h, f, mask)
    e = h.dEL[[h.expression_names.index(n) for n in ("smile","jaw_open","squint","lip_purse")]]
    other = np.isin(h.roles, ("lid","lip")) & f["keep"]
    if other.sum() >= 10:
        j = np.einsum("ijk,nik->ijn", f["j"], e).reshape(len(b)*2, -1)
        a = j[np.repeat(other,2)]
        coeff = np.linalg.solve(a.T @ a + .45*np.eye(a.shape[1]), a.T @ b[other].ravel())
        b -= (j @ np.clip(coeff, -.24, .24)).reshape(b.shape)
    return b


def _frames(h, rows, beta, views):
    frames = []
    for view in views:
        # Preserve any refinement that is already part of this photograph.
        posed = replace(h, V=h.V+mimic.offset(h,view))
        for f in detail._frames(posed, rows, beta, [view]):
            exp = f["exp"]
            if (abs(f["yaw"]) > 51 or abs(exp["smile"]) > .56 or
                    abs(exp["squint"]) > .36 or abs(exp["lip_purse"]) > .30
                    or abs(exp["jaw_open"]) > .30):
                continue
            f["keep"] &= ~np.isin(h.ids,view.get("large_residual_ids", ()))
            b = _residual(h,f)
            if b is not None:
                frames.append(dict(f, target=b))
    return frames


def _design(h, frames, region, w):
    """Collect bilateral evidence and projection derivatives in frozen cameras."""
    idx = {int(k):i for i,k in enumerate(h.ids)}
    direction = np.ones_like(h.V)
    direction[:,0] = np.sign(h.V[:,0])
    scale = h.anchors(w[:,None] * direction)
    samples = []
    for f in frames:
        if region=="chin_pad" and abs(f["exp"]["jaw_open"]) > .17:
            continue
        found = []
        for left, right, trust in _PAIRS[region]:
            pair = list(dict.fromkeys((idx[left],idx[right])))
            if f["keep"][pair].all():
                found.append((pair, trust))
        if len(found) < 2:
            continue
        ids = np.array([i for pair,_ in found for i in pair])
        a = f["j"][ids]*scale[ids,None,:]
        b = f["target"][ids]
        quality = min(1.,f["scale"]/17.) * max(.55,1.-abs(f["exp"]["smile"])*.72)
        q = np.array([trust for pair,trust in found for _ in pair])
        q *= quality/q.sum()
        samples.append(dict(a=a, b=b, weight=q, raw=f["res"][ids],
                            group=f["group"], index=f["index"], scale=f["scale"],
                            yaw=f["yaw"], ids=ids, pair_count=len(found)))
    # With enough identified sessions, unknown labels cannot cast an extra
    # vote, supply the missing camera baseline or license a depth estimate.
    named = [s for s in samples if s["group"]!="unknown"]
    return named if len({s["group"] for s in named}) >= 2 else samples


def _depth_ready(samples, *, fold=False):
    slant = [s for s in samples if abs(s["yaw"])>=27. and s["scale"]>=12.
             and s["group"]!="unknown"]
    # An oblique shot in a burst is not a second depth measurement. Require
    # independent cameras. The held-out refit may retain just one of them.
    if len({s["group"] for s in slant}) < (1 if fold else 2):
        return False
    angles = [s["yaw"] for s in samples if s["scale"]>=12. and s["group"]!="unknown"]
    if np.ptp(angles) < (24. if fold else 41.) or max(map(abs, angles)) < (27. if fold else 32.):
        return False
    counts = Counter(s["group"] for s in slant)
    a = np.vstack([s["a"].reshape(-1,3)/np.sqrt(counts[s["group"]]) for s in slant])
    # Reject depth that is nearly parallel to a tangent column.
    z = a[:,2]
    ortho = z-a[:,:2]@np.linalg.lstsq(a[:,:2],z,rcond=None)[0]
    return np.linalg.norm(ortho) > .21*np.sqrt(len(counts))


def _estimate(samples, region, allow_depth):
    axes = [2] if region=="chin_pad" else ([0,1,2] if allow_depth else [0,1])
    counts = Counter(s["group"] for s in samples)
    a = np.vstack([s["a"].reshape(-1,3) for s in samples])[:,axes]
    b = np.concatenate([s["b"].ravel() for s in samples])
    w = np.concatenate([s["weight"]/counts[s["group"]] for s in samples])
    w /= w.sum()
    # Softly suppress detector and binding outliers, preserving sign. The
    # ridge is stronger on Z so an uncertain depth retreats toward the parent.
    reg = np.diag(np.array([.11,.11,.135])[axes])
    robust = 1.
    for _ in range(5):
        atw = a.T * np.repeat(w*robust, 2)
        coeff = np.linalg.solve(atw @ a + reg, atw @ b)
        err = np.linalg.norm((b-a@coeff).reshape(-1,2), axis=1)
        robust = 1./np.sqrt(1.+(err/.155)**2)
    x = np.zeros(3)
    x[axes] = coeff
    return x


def _metrics(samples, x, *, raw=False):
    """Use Euclidean residuals on exactly the same points and cameras."""
    groups = sorted({s["group"] for s in samples})
    results = []
    for g in groups:
        rows = []
        for s in samples:
            if s["group"] == g:
                b = s["raw"] if raw else s["b"]
                d = np.linalg.norm(b - s["a"]@x, axis=1)
                rows.append((np.average(d,weights=s["weight"]),np.percentile(d,90)))
        results.append(np.mean(rows,axis=0))
    return np.mean(results,axis=0)


def _robust_axes(samples, x, region, weak):
    """Leave out whole capture sessions and rebuild the candidate per fold."""
    label = "index" if weak else "group"
    folds = sorted({s[label] for s in samples})
    wins = np.zeros(3, int)
    for fold in folds:
        train = [s for s in samples if s[label]!=fold]
        test = [s for s in samples if s[label]==fold]
        depth = bool(x[2]) and _depth_ready(train, fold=True)
        if region=="chin_pad" and not depth:
            continue
        trial = _estimate(train,region,depth)
        for axis in np.flatnonzero(x*trial > 0.):
            # Measure the held-out directional derivative, independently on
            # each side. A single shifted temple or a corner cannot win.
            before = trial.copy()
            before[axis] = 0.
            gains = []
            for s in test:
                change = s["a"][:,:,axis]*np.clip(trial[axis],-.14,.14)
                err = s["b"] - s["a"]@before
                gain = np.linalg.norm(err,axis=1)-np.linalg.norm(err-change,axis=1)
                cols = 1 if region=="chin_pad" else 2
                g = gain.reshape(-1,cols)
                weight = s["weight"].reshape(-1,cols)
                gains.append(np.average(g,weights=weight,axis=0))
            if np.mean(gains) > .001 and np.min(np.mean(gains,axis=0)) > -.002:
                wins[axis] += 1
    need = max(2,len(folds)//2+1)
    x = np.where(wins>=need,x,0.)
    return x, dict(total=len(folds), required=need, wins=wins.tolist())


def _conflicts(h, samples, x, weak):
    """A supported surface motion must taper before repeatable dissent.

    Paired landmarks at the edge of a patch can slide in the opposite
    direction. Do not force them to follow the patch, or try to sculpt the
    exact opposite offset from that single pair either.
    """
    events = {}
    for s in samples:
        gain = np.linalg.norm(s["raw"],axis=1) - np.linalg.norm(s["raw"]-s["a"]@x,axis=1)
        for ids, gain_pair in zip(s["ids"].reshape(-1,2),gain.reshape(-1,2)):
            pair = tuple(map(int,h.ids[ids]))
            label = s["index"] if weak else s["group"]
            events.setdefault(pair,{}).setdefault(label,[]).append(gain_pair)
    protect = []
    for pair, by_session in events.items():
        evidence = np.array([np.mean(g,axis=0) for g in by_session.values()])
        if (np.sum(np.max(evidence,axis=1)<-.012)>=max(2,len(evidence)//2+1)
                and np.mean(evidence)<-.018):
            protect.append(list(pair))
    return protect


def _fade_at(pairs):
    """One mesh distance field for every affected region. Keep symmetry exact."""
    base = load_head()
    lock = np.isin(base.ids,np.asarray(pairs).ravel())[:,None] & (base.bary>1.e-6)
    a,b = base.F.ravel(),np.roll(base.F,-1,axis=1).ravel()
    graph = csr_matrix((np.linalg.norm(base.V[a]-base.V[b],axis=1),(a,b)),
                       shape=(len(base.V),len(base.V)))
    dist = dijkstra(graph,indices=base.tri[lock],min_only=True)
    u = np.clip(dist/1.58,0.,1.)
    return u*u*(3.-2.*u)


def _solve(h, region, samples, w):
    zero = np.zeros_like(h.V)
    groups = {s["group"] for s in samples}
    named = groups-{"unknown"}
    weak = len(named)<2
    info = dict(reason="weak_support", views=len(samples), groups=len(named),
                depth=False, asymmetry=False, weak=weak,
                indices=[s["index"] for s in samples])
    if len(samples)<2:
        return zero, info
    if weak:
        # Ordinary unsorted photos need no event labels. When their angles
        # are distinct, cap a provisional planar fit and label it explicitly.
        angles = [s["yaw"] for s in samples]
        if len(samples)<3 or np.ptp(angles)<16. or region=="chin_pad":
            return zero, info
    depth = not weak and _depth_ready(samples)
    if region=="chin_pad" and not depth:
        return zero, info
    x = _estimate(samples, region, depth)
    x[np.abs(x)<.015] = 0.
    if not np.any(x):
        return zero, dict(info, reason="no_signal")
    x, info["folds"] = _robust_axes(samples,x,region,weak)
    if not np.any(x):
        return zero, dict(info, reason="inconsistent")
    if weak:
        x *= .5
    # A hard clamp made distinct people share exactly the same cheek key
    # whenever residuals exceeded the cap. Smooth saturation preserves order.
    norm = np.linalg.norm(x)
    cap = .064 if weak else _CAP[region]
    x *= np.tanh(norm/cap)*cap/norm
    protected = _conflicts(h,samples,x,weak) if region!="chin_pad" else []
    if protected:
        info["protected_pairs"] = protected
        fade = _fade_at(protected)
        ratio = h.anchors(fade[:,None]).ravel()
        samples = [dict(s,a=s["a"]*ratio[s["ids"],None,None]) for s in samples]
    # Require support from more than one pair and from both sides in total.
    if region!="chin_pad":
        pairs, balance = {}, {}
        for s in samples:
            label = s["index"] if weak else s["group"]
            b = s["b"]
            gain = np.linalg.norm(b,axis=1)-np.linalg.norm(b-s["a"]@x,axis=1)
            vote = np.average(gain.reshape(-1,2), weights=s["weight"].reshape(-1,2),axis=0)
            balance.setdefault(label,[]).append(vote)
            for i,g in zip(s["ids"][::2], gain.reshape(-1,2)):
                pairs.setdefault(int(i),{}).setdefault(label,[]).append(g)
        def aggregate(events):
            return np.mean([np.mean(vals,axis=0) for vals in events.values()],axis=0)
        gains = [aggregate(values) for values in pairs.values()]
        hits = sum(g.mean()>.003 and min(g)>-.006 for g in gains)
        if hits<2 or min(aggregate(balance))<=.001:
            return zero, dict(info, reason="inconsistent")
    start = np.zeros(3)
    p,q = (_metrics(samples,t,raw=True) for t in (start,x))
    info["score"] = dict(mean_mm=[float(p[0]*10),float(q[0]*10)],
                         p90_mm=[float(p[1]*10),float(q[1]*10)])
    if q[0] > p[0]-.002 or q[1] > p[1]+.012:
        return zero, dict(info, reason="regression")
    field = w[:,None]*x[None,:]
    field[:,0] *= np.sign(h.V[:,0])
    return field, dict(info,reason="single_session" if weak else "accepted",
                       depth=bool(x[2]),coefficients_cm=x.tolist())


def final_score(h, rows, beta, views, samples, delta):
    """Reproject the final aggregate, including fades, caps and neighboring keys."""
    by_index={int(v["index"]):v for v in views}
    stats={}
    for s in samples:
        i=s["index"]
        view=by_index[i]
        x=h.deform(beta,view["expression"])+mimic.offset(h,view)
        camera=[np.asarray(view[k],float) for k in ("K","R","t")]
        target=np.asarray(rows[i]["xy"],float)[h.ids[s["ids"]]]
        def errors(v):
            uv=project(h.anchors(v)[s["ids"]],*camera)
            err=np.linalg.norm(uv-target,axis=1)/s["scale"]
            return [np.average(err,weights=s["weight"]),np.percentile(err,90)]
        stats.setdefault(s["group"],[]).append([errors(x),errors(x+delta)])
    if not stats:
        return None
    p,q=np.mean([np.mean(g,axis=0) for g in stats.values()],axis=0)
    if not np.isfinite([p,q]).all() or q[0]>p[0]-.001 or q[1]>p[1]+.012:
        return None
    return dict(scope="final_neutral",mean_mm=[float(p[0]*10),float(q[0]*10)],
                p90_mm=[float(p[1]*10),float(q[1]*10)])


def propose(h, rows, beta, views, *, evidence=None):
    """Propose independent tangent changes. Z needs replicated oblique views."""
    frames = _frames(h,rows,beta,views)
    fields = tissue_basis.weights(h)
    result = {}
    # There are no directly bound infraorbital points. Continue the malar
    # displacement smoothly toward a fixed lid, never recover a separate
    # tear trough or hollow from an image's dark pixels.
    upper = fields["malar"] + .34*fields["orbital"]
    for region in _PAIRS:
        w = upper if region=="malar" else fields[region]
        samples = _design(h,frames,region,w)
        d,info = _solve(h,region,samples,w)
        if evidence is not None:
            evidence[region]=samples
        if region=="malar":
            ratio = np.divide(.34*fields["orbital"],w,out=np.zeros_like(w),where=w>0)[:,None]
            result["orbital"] = (d*ratio,dict(reason="indirect" if np.any(d) else info["reason"],
                        views=info["views"],groups=info["groups"], depth=info["depth"],
                        asymmetry=False,weak=info["weak"]))
            d = d*(1.-ratio)
        result[region] = (d,info)
    # Neighboring brushes overlap, so respect protected pairs across the sum.
    opposed = [pair for d,r in result.values() if np.any(d) for pair in r.get("protected_pairs",())]
    if opposed:
        fade = _fade_at(opposed)
        for name,(d,report) in result.items():
            result[name] = d*fade[:,None],report
    return result

