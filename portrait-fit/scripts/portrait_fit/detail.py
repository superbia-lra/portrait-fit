"""A bounded residual fit on a fixed identity, expression and camera solution.

One shared offset field lives in model centimetres. Landmarks constrain local
patches along the surface. No photographs, iris landmarks or held-out rows are
used here. Offsets are reversible and never change the identity parameter basis.
"""
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import jaw
from .detail_guard import issues
from .evidence import pose_yaw
from .surface import visible
from .store import group_id


# Region, anchors, radius of support, upper limit per vertex (cm).
# Width and vertical position can be observed frontally. A separate gate below
# controls depth. Neither the inner lip seam nor the eyeball is a free handle.
PATCHES = {
    "eyes": (("corner", "lid"), 1.23, .115),
    "nose": (("bridge", "nose"), 1.86, .155),
    "lips": (("lip",), 1.64, .115),
    "chin": (("chin",), 2.22, .155),
}
_VERSION = "local-surface-1"
_MIRROR = np.array([-1.,1.,1.])


def offset(head, solution):
    """Decode only the checked layer. An original 0.1 solution has none."""
    out = np.zeros_like(head.V)
    data = solution.get("detail")
    if data is None:
        return out
    try:
        idx = np.asarray(data["indices"])
        delta = np.asarray(data["offsets"],float)
        valid = (data["schema"] == _VERSION and data["topology"] == head.fingerprint
                 and idx.ndim == 1 and (len(idx) == 0 or
                    (idx.dtype.kind in "iu" and idx.min() >= 0 and idx.max() < len(out)
                     and np.all(idx[1:] > idx[:-1]))))
        if valid and not len(idx) and delta.shape == (0,):
            return out
        if (not valid or delta.shape != (len(idx),3) or not np.isfinite(delta).all()
                or np.max(np.linalg.norm(delta,axis=1),initial=0.) > .200001):
            raise ValueError
        out[idx] = delta
    except (TypeError, KeyError, ValueError, OverflowError, IndexError) as exc:
        raise ValueError("自动精修层损坏或与当前底模不兼容") from exc
    return out


@lru_cache(maxsize=2)
def _weights(fingerprint, vertices, quad, tri, bary, ids, roles):
    # Keyed by the exact validated head; build only on the first portrait.
    v = np.frombuffer(vertices,"<f8").reshape(-1,3)
    f = np.frombuffer(quad,"<i4").reshape(-1,4)
    t = np.frombuffer(tri,"<i4").reshape(-1,3)
    b = np.frombuffer(bary,"<f8").reshape(-1,3)
    anchors = np.einsum("ijk,ij->ik",v[t],b)
    n = len(v)
    mirror = cKDTree(v).query(v*_MIRROR)[1]
    if not (np.array_equal(mirror[mirror],np.arange(n)) and
            np.allclose(v[mirror],v*_MIRROR,atol=1.e-5)):
        raise ValueError("底模不支持镜像保护")
    i,j = f.ravel(),np.roll(f,-1,axis=1).ravel()
    graph = csr_matrix((np.linalg.norm(v[i]-v[j],axis=1),(i,j)),shape=(n,n))
    smooth = csr_matrix((1/np.bincount(i)[i],(i,j)),shape=(n,n))
    out = {}
    for zone,(names,radius,_) in PATCHES.items():
        seeds = np.flatnonzero(np.isin(roles,names) & (anchors[:,0]<=1.e-4)
                               & ~np.isin(ids,[13,14,78,308]))
        dist = dijkstra(graph,indices=t[seeds].ravel(),limit=radius).reshape(len(seeds),3,n)
        dist += np.linalg.norm(v[t[seeds]]-anchors[seeds,None],axis=2)[:,:,None]
        u = np.minimum(1.,dist.min(axis=1)/radius)
        w = ((1-u)**4*(4*u+1)).T
        # Preserve the peak of sparsely supported controls, blend broad
        # overlapping patches smoothly. No shortcut across mouth or eyelid.
        w /= np.maximum(.10, np.max(w,axis=0,keepdims=True))
        for _ in range(2):
            w = .74*w + .26*(smooth@w)
        mids = np.abs(anchors[seeds,0]) < 1.e-4
        w[:,mids] = (w[:,mids]+w[mirror][:,mids])*.5
        w /= np.maximum(1., w.sum(1)+w[mirror][:,~mids].sum(1))[:,None]
        w[w < .001] = 0.
        out[zone] = seeds,mids,w
    return mirror,out


def _basis(h):
    return _weights(h.fingerprint,h.V.astype("<f8").tobytes(),h.F.astype("<i4").tobytes(),
                    h.tri.astype("<i4").tobytes(),h.bary.astype("<f8").tobytes(),
                    tuple(map(int,h.ids)),tuple(map(str,h.roles)))


def _frames(h,rows,beta,views):
    """Pixel Jacobians in face-centred cm units, frozen across both variants."""
    frames, seen = [], set()
    for view in views:
        row = rows[view["index"]]
        token = row.get("pixel_hash") or row.get("sha256") or ("view",view["index"])
        if row["status"] != "ok" or token in seen or row.get("source") == "manual_sparse":
            continue
        seen.add(token)
        yaw = pose_yaw(view)
        if abs(yaw) > 62:
            continue
        k,r,t = [np.asarray(view[key],float) for key in ("K","R","t")]
        e = np.asarray(view["expression"],float)
        v = h.deform(beta,e)
        p = h.anchors(v) @ r.T + t.ravel()
        uv = p[:,:2]/p[:,2:]
        focal = np.diag(k)[:2]
        target = np.asarray(row["xy"],float)[h.ids]
        keep = (np.asarray(row["weights"])[h.ids] > 0) & np.isfinite(target).all(1)
        keep &= np.isin(h.ids,view.get("used_ids",h.ids)) & visible(h,v,k,r,t)
        keep &= (target>=-.5).all(1) & (target<[row["width"],row["height"]]).all(1)
        if keep.sum() < 18:
            continue
        scale = float(np.mean(focal)/np.median(p[keep,2]))
        if scale < 7.:  # approximately 75 pixels from the bridge to chin
            continue
        j = (r[:2]-uv[:,:,None]*r[2])*(focal[None,:,None]/(scale*p[:,2,None,None]))
        residual = (target - (uv*focal+k[:2,2]))/scale
        residual[~keep] = 0.
        keep &= np.linalg.norm(residual,axis=1) < .72
        group = group_id(row)
        known = (row.get("asymmetry_allowed") is True and
                 isinstance(row.get("transform",{}).get("mirror"),bool) and group!="unknown")
        frames.append(dict(keep=keep,j=j,res=residual,pred=uv*focal/scale,yaw=yaw,group=group,known=known,
                           exp=dict(zip(h.expression_names,e)),scale=scale,index=view["index"]))
    return frames


def _eligible(zone,frame):
    e = frame["exp"]
    if zone=="eyes":
        return abs(e["squint"]) < .32 and abs(e["brow_raise"]) < .48 and abs(e["smile"]) < .64
    if zone=="lips":
        return abs(e["smile"]) < .42 and abs(e["lip_purse"]) < .25 and e["jaw_open"] < .25
    if zone=="chin":
        return e["jaw_open"] < .32
    return True


def _support(h,frames,zone):
    roles = np.isin(h.roles,PATCHES[zone][0])
    minimum = {"eyes":6,"nose":6,"lips":6,"chin":2}[zone]
    usable = [f for f in frames if _eligible(zone,f) and (f["keep"] & roles).sum()>=minimum]
    available = np.zeros(len(h.ids),bool)
    depth = np.zeros_like(available)
    for i in np.where(roles)[0]:
        a = [f["yaw"] for f in usable if f["keep"][i]]
        if len(a) >= 2:
            available[i] = True
            depth[i] = zone!="eyes" and np.ptp(a) >= 30. and np.max(np.abs(a)) >= 32.
    if zone=="nose" and not (depth & (h.roles=="nose")).any():
        depth[:] = False
    return usable,available,depth,minimum


def _modes(h,beta,zone,basis,support,depth,odd):
    """Symmetric modes first. Odd (left/right) modes require separate approval."""
    mirror,patches = basis
    seeds,mid,w = patches[zone]
    v = h.deform(beta)
    partner = cKDTree(h.L).query(h.L*_MIRROR)[1]
    cols = []
    for n,i in enumerate(seeds):
        other = partner[i]
        if not (support[i] and support[other] if odd else support[i] or support[other]):
            continue
        # A weak side never licenses a depth measurement on its own.
        for axis in ((1,) if zone=="eyes" else (0,1,2)):
            if (mid[n] and (odd or axis == 0)) or (axis == 2 and (odd or not depth[i])):
                continue
            field = np.zeros_like(v)
            field[:,axis] = w[:,n]
            if not mid[n]:
                field += (-1 if odd else 1)*field[mirror]*_MIRROR
            if zone=="eyes":
                # Tangential first variation of the sphere, fading toward the
                # canthi. A small second-order radial change is safer than a
                # linear displacement through the eye.
                eyes = h.eye_centers(beta)
                radial = v-eyes[(v[:,0]>0).astype(int)]
                fade = np.clip((radial[:,2]-.26)/.72,0.,1.)
                field[:,2] = -fade*radial[:,axis]*field[:,axis]/np.maximum(.75,radial[:,2])
            cols.append(field)
    return np.asarray(cols) if cols else np.empty((0,len(v),3))


def _stabilize(h,f,mask):
    """Screen similarity drift is camera uncertainty, not an anatomical feature."""
    stable = f["keep"] & np.isin(h.roles,("corner","bridge","cheek","forehead")) & ~mask
    if stable.sum()<7:
        return f["res"]
    q=f["pred"] - f["pred"][stable].mean(0)
    # The two linear terms represent scale and rotation about the local centre.
    eye=np.broadcast_to(np.eye(2),(len(q),2,2))
    design=np.concatenate((eye,q[:,:,None],(q[:,::-1]*[-1.,1.])[:,:,None]),axis=2)
    a=design[stable].reshape(-1,4)
    b=f["res"][stable].ravel()
    weights=np.ones(len(b))
    for _ in range(3):
        aw=a.T*weights
        x=np.linalg.solve(aw@a+1.e-6*np.eye(4), aw@b)
        err=np.linalg.norm((b-a@x).reshape(-1,2),axis=1)
        weights=np.repeat(np.minimum(1.,.1/np.maximum(.01,err)),2)
    # Avoid chasing random errors in a small set of anchor points.
    if np.sum(weights*(a@x-b)**2) > .65*np.sum(weights*b*b):
        x[2:]=0.
        x[:2]=np.clip(np.median(f["res"][stable],axis=0),-.055,.055)
    dx=np.clip(x,[-.29,-.29,-.06,-.04],[.29,.29,.06,.04])
    return f["res"] - design@dx


_CHAINS = (
    (33,161,160,159,158,157,133),(33,163,144,145,153,154,133),
    (263,388,387,386,385,384,362),(263,390,373,374,380,381,362),
)


def _curves(h,frame,residual):
    """Compare the lid arc across the canthal line. Sampling tangents are free."""
    lookup = {k:i for i,k in enumerate(h.ids)}
    b=residual.copy()
    for chain in _CHAINS:
        ids=np.array([lookup[k] for k in chain])
        if not frame["keep"][ids[[0,-1]]].all():
            continue
        ids=ids[frame["keep"][ids]]
        if len(ids)<5:
            continue
        p=frame["pred"][ids]
        q=p+residual[ids]
        along=p[-1]-p[0]
        along /= max(.1,np.linalg.norm(along))
        n=np.array([-along[1],along[0]])
        t=(p-p[0])@along
        u=(q-q[0])@along
        if min(t[-1],u[-1])<1. or np.any(np.diff(t)<.01) or np.any(np.diff(u)<.01):
            continue
        height=np.interp(t/t[-1],u/u[-1],q@n)
        b[ids]=(height-p@n)[:,None]*n[None,:]
    return b


def _prepare(h,zone,frames,mask):
    """Remove pose drift and residual expression modes before sculpting."""
    counts = Counter(f["group"] for f in frames)
    samples = []
    action = {"eyes":("squint","brow_raise","smile"), "lips":("jaw_open","smile","lip_purse"),
              "nose":(), "chin":("jaw_open",)}[zone]
    expr = h.dEL[[h.expression_names.index(n) for n in action]]
    # Solve an expression nuisance term per photo in the tested region only.
    # Weak Tikhonov regularization also covers almost-invisible actions.
    for frame in frames:
        idx = np.flatnonzero(frame["keep"] & mask)
        if not len(idx):
            continue
        j = frame["j"][idx]
        stable = _stabilize(h,frame,mask)
        b = (_curves(h,frame,stable) if zone=="eyes" else stable)[idx]
        if len(action):
            nuisance = np.einsum("ijk,nik->ijn",j,expr[:,idx]).reshape(-1,len(action))
            coef = np.linalg.solve(nuisance.T@nuisance+.0005*np.eye(len(action)),nuisance.T@b.ravel())
            b -= (nuisance@np.clip(coef,-.9,.9)).reshape(b.shape)
        conf = h.confidence[idx]**.5
        conf *= np.where(np.isin(h.ids[idx],[13,14,78,308]),.23,1.)
        quality = min(1.,frame["scale"]/16.)*max(.55,1.-abs(frame["yaw"])/130.)
        weight = (conf*quality / counts[frame["group"]] / len(counts))
        weight *= np.minimum(1.,.18/np.maximum(.001,np.linalg.norm(b,axis=1)))
        samples.append(dict(hits=idx,j=j,b=b,weight=weight,group=frame["group"],known=frame["known"] and abs(frame["yaw"])<=24.,
                            index=frame["index"],raw=frame["res"][idx]))
    return samples


def _prediction(d,sample):
    return np.einsum("ijk,ik->ij",sample["j"],d[sample["hits"]])


def _fit(h,modes,samples,penalty,prior=None):
    if not len(modes):
        return np.zeros_like(h.V)
    fields = h.anchors(modes)
    if prior is None:
        prior = np.zeros_like(h.L)
    matrices,targets,weights = [],[],[]
    for s in samples:
        matrices.append(np.einsum("ijk,nik->ijn",s["j"],fields[:,s["hits"]]).reshape(-1,len(fields)))
        targets.append((s["b"]-_prediction(prior,s)).ravel())
        weights.append(np.repeat(s["weight"],2))
    a,b,w = np.vstack(matrices),np.concatenate(targets),np.concatenate(weights)
    w = w/max(1.e-8,sum(float(s["weight"].mean()) for s in samples))
    reg = penalty*np.eye(len(fields))
    norms = np.ones_like(w)
    for _ in range(3):
        aw = a.T*(w*norms)
        x = np.linalg.solve(aw@a+reg,aw@b)
        err = np.linalg.norm((a@x-b).reshape(-1,2),axis=1)
        norms = np.repeat(1./np.sqrt(1.+(err/.118)**2),2)
    return np.einsum("i,ijk->jk",np.clip(x,-.23,.23),modes)


def _agree(anchors,samples,prior=None):
    # Positive first-order benefit must repeat. Insist on at least two
    # supporting frames and, where available, two distinct capture groups.
    gain = Counter()
    votes = 0
    for s in samples:
        v = _prediction(anchors,s)
        target = s["b"] if prior is None else s["b"]-_prediction(prior,s)
        score = np.sum((2*target-v)*v*s["weight"][:,None])
        gain[s["group"]] += float(score)
        votes += int(score>1.e-6)
    return votes>=2 and sum(x>1.e-6 for x in gain.values())>=min(2,len(gain))


def _asymmetric(h,modes,samples,base):
    """Accept only the direction shared across known independent groups."""
    groups = sorted({s["group"] for s in samples if s["known"]})
    if not len(modes) or len(groups)<2:
        return np.zeros_like(h.V)
    known=[]
    partners=cKDTree(h.L).query(h.L*_MIRROR)[1]
    for sample in samples:
        if not sample["known"]:
            continue
        keep=np.isin(partners[sample["hits"]],sample["hits"])
        if np.sum(keep)<4:
            continue
        known.append({k:v[keep] if k in ("hits","j","b","weight","raw") else v
                      for k,v in sample.items()})
    groups=sorted({s["group"] for s in known})
    if len(groups)<2:
        return np.zeros_like(h.V)
    prior = h.anchors(base)
    changes = []
    for g in groups:
        changes.append(_fit(h,modes,[s for s in known if s["group"]==g],.19,prior))
    # At least two agreeing groups for each active vertex component.
    a = np.asarray(changes)
    center = np.median(a,axis=0)
    ok = np.sum((a*np.sign(center))>.002,axis=0)>=max(2,len(groups)//2+1)
    result = .72*np.where(ok,center,0.)
    if np.max(np.linalg.norm(result,axis=1)) < .009 or not _agree(h.anchors(result),known,prior):
        return np.zeros_like(result)
    return result


def _score(samples,d):
    """Fixed, untrimmed 2-D diagnostics, in approximate model units."""
    before,after,weights = [],[],[]
    for s in samples:
        v = _prediction(d,s)
        before.extend(np.linalg.norm(s["raw"],axis=1))
        after.extend(np.linalg.norm(s["raw"]-v,axis=1))
        weights.extend(s["weight"])
    return dict(points=len(before),
                mean_mm=[round(float(np.average(a,weights=weights))*10,5) for a in (before,after)],
                p90_mm=[round(float(np.percentile(a,90))*10,5) for a in (before,after)])


def _bounded(delta,limit):
    return delta*min(1.,limit/max(1.e-10,float(np.linalg.norm(delta,axis=1).max())))


def _replicates(h,modes,samples):
    """Fit without one group (or one frame for a single session) at a time."""
    key = "group" if len({s["group"] for s in samples})>1 else "index"
    labels = sorted({s[key] for s in samples})
    if len(labels) < 2:
        return 0, len(labels)
    hits = 0
    # Fixed folds keep the cost bounded even in a large collection.
    folds = min(6,len(labels))
    for number in range(folds):
        omitted = set(labels[number::folds])
        test = [s for s in samples if s[key] in omitted]
        train = [s for s in samples if s[key] not in omitted]
        d = h.anchors(_fit(h,modes,train,.095))
        gain = 0.
        for s in test:
            v = _prediction(d,s)
            gain += float(np.sum((2*s["b"]-v)*v*s["weight"][:,None]))
        hits += int(gain > 1.e-6)
    return hits,folds


def _still_visible(h,beta,views,frames,previous,change,mask):
    """Visibility is a constraint. Do not reward a disappearing measurement."""
    by_id = {v["index"]:v for v in views}
    for f in frames:
        active=f["keep"] & mask
        if not np.any(active):
            continue
        view=by_id[f["index"]]
        source=h.deform(beta,view["expression"])+previous
        k,r,t=(np.asarray(view[name],float) for name in ("K","R","t"))
        ok=visible(h,source+change,k,r,t)
        if (active & ~ok & visible(h,source,k,r,t)).any():
            return False
    return True


ZONES=(*PATCHES,"jaw")


def _packed(change):
    idx=np.flatnonzero(np.any(change!=0.,axis=1))
    return dict(indices=idx.tolist(),offsets=change[idx].tolist())


def components(head,solution):
    """A local reset can only remove a verified term of the saved sum."""
    data=solution.get("detail")
    if not data or "parts" not in data:
        return {}
    parts=data["parts"]
    if (not isinstance(parts,dict) or set(parts)!=set(data["applied"]) or
            not set(parts)<=set(ZONES)):
        raise ValueError("自动精修分区不完整")
    layers={}
    for zone,part in parts.items():
        term=dict(part,schema=data["schema"],topology=data["topology"])
        layers[zone]=offset(head,{"detail":term})
    if not np.allclose(sum(layers.values(),np.zeros_like(head.V)),offset(head,solution),rtol=0.,atol=1.e-9):
        raise ValueError("自动精修分区与整体修形不符")
    return layers


def compute(head,rows,beta,views,*,only=None):
    """Fit details without retuning the cameras, pose actions or broad shape."""
    h = head
    allowed=set(ZONES if only is None else only)
    if not allowed or not allowed<=set(ZONES):
        raise ValueError("无效的精修部位")
    frames = _frames(h,rows,beta,views)
    basis = _basis(h)
    total = np.zeros_like(h.V)
    info = dict(schema=_VERSION,topology=h.fingerprint,applied=[],regions={},parts={},
                eligible=len(frames),frames=len(views))
    poses = [v["expression"] for v in views]
    for zone,(_,_,limit) in PATCHES.items():
        usable,mask,depth,minimum = _support(h,frames,zone)
        record = dict(views=len(usable),groups=len(set(f["group"] for f in usable)),
                      depth=bool(depth.any()),asymmetry=False,reason="weak_support")
        info["regions"][zone] = record
        if zone not in allowed:
            record["reason"]="excluded"
            continue
        if mask.sum() < minimum:
            continue
        samples = _prepare(h,zone,usable,mask)
        modes = _modes(h,beta,zone,basis,mask,depth,False)
        symmetric = _fit(h,modes,samples,.085)
        odd = _modes(h,beta,zone,basis,mask,depth,True)
        side = _bounded(_asymmetric(h,odd,samples,symmetric),.048)
        candidate = _bounded(symmetric+side,limit)
        record["reason"] = "little_signal"
        if np.max(np.linalg.norm(candidate,axis=1)) < .012:
            continue
        record["reason"] = "inconsistent"
        passed,folds = _replicates(h,modes,samples)
        record["folds"] = [passed,folds]
        if passed < max(2,folds//2+1):
            continue
        for fraction in (1.,.65,.4,.22):
            change = candidate*fraction
            if np.max(np.linalg.norm(change,axis=1)) < .010:
                break
            anchors = h.anchors(change)
            if not _agree(anchors,samples):
                continue
            score = _score(samples,anchors)
            start,end = score["mean_mm"]
            high,tail = score["p90_mm"]
            if end >= start-.001 or tail > high*1.04+.01:
                record["reason"] = "regression"
                continue
            next_delta = total+change
            if np.max(np.linalg.norm(next_delta,axis=1)) > .2:
                record["reason"] = "limit"
                continue
            problems = issues(h,beta,next_delta,poses)
            if problems:
                record.update(reason="geometry",guard=problems)
                continue
            if not _still_visible(h,beta,views,frames,total,change,np.isin(h.roles,PATCHES[zone][0])):
                record["reason"]="visibility"
                continue
            record.update(reason="accepted",asymmetry=bool(side.any()),score=score,
                          fraction=fraction,max_mm=round(float(np.linalg.norm(change,axis=1).max())*10,4))
            info["applied"].append(zone)
            info["parts"][zone]=_packed(change)
            total = next_delta
            break
    if "jaw" in allowed:
        lower,summary=jaw.propose(h,rows,beta,views,frames,total)
    else:
        summary=dict(reason="excluded",views=0,groups=0,depth=False,asymmetry=False)
    info["regions"]["jaw"]=summary
    if summary["reason"]=="accepted":
        total+=lower
        info["applied"].append("jaw")
        info["parts"]["jaw"]=_packed(lower)
    info.update(_packed(total))
    return info
