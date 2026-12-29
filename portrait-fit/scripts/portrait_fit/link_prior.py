"""Weak smile slopes for one person's independently measured pose residuals.

Input values are signed fractions of each local mode's limit. A missing mode is
unobserved. Zero is a measurement. Callers remove image aliases with
tissue_sources.select before creating records and reserve evaluation points
before estimating any of these quantities. No image coordinates are read here.

Thresholds are conservative working assumptions for the current expression
basis, not calibrated confidence intervals. Yaw is signed in degrees. Match
similar cameras and quiet jaw, eye and lip poses so opening the mouth or
squinting alone cannot supply the smile contrast.
"""
from collections import defaultdict
from itertools import combinations, product
from math import isfinite, log
from statistics import median

from .store import group_id


_SPAN = .20
_MATCH = (12., .15, .15, .15)  # yaw, jaw, squint, purse


def _pose(record):
    p = tuple(float(record[k]) for k in ("smile", "yaw", "jaw", "squint", "purse"))
    smile, yaw, jaw, squint, purse = p
    if (0. <= smile <= 1. and abs(yaw) <= 32. and 0. <= jaw <= .35
            and abs(squint) <= .40 and abs(purse) <= .30):
        return p
    return None


def _near(a, b):
    return all(abs(x-y) <= limit+1.e-10 for x, y, limit in zip(a[1:], b[1:], _MATCH))


def _samples(records, exclude):
    # Reject a reused source index with conflicting metadata or coefficients.
    # Repeated copies with new indices in one burst also get just one vote.
    by_index = defaultdict(set)
    for row in records:
        group = group_id(row)
        entries = by_index[row["index"]]
        if group in ("unknown", exclude) or (pose := _pose(row)) is None:
            entries.add(None)
            continue
        values = tuple(sorted((k, float(v)) for k, v in row["values"].items()
                              if -1. <= v <= 1.))
        entries.add((group, pose, values))
    modes = defaultdict(lambda: defaultdict(set))
    for entries in by_index.values():
        if len(entries) != 1 or None in entries:
            continue
        group, pose, values = next(iter(entries))
        for name, value in values:
            modes[name][group].add((pose, value))
    return modes


def _profile(samples):
    # Each pair of sessions contributes one median secant. Within a session
    # pair require a two-thirds consensus. Never infer a neutral intercept.
    votes = {}
    support = defaultdict(set)
    for a, b in combinations(sorted(samples), 2):
        contrasts = []
        for (p, u), (q, v) in product(samples[a], samples[b]):
            if abs(p[0]-q[0]) >= _SPAN-1.e-10 and _near(p, q):
                contrasts.append(((u-v)/(p[0]-q[0]), p, q))
        if not contrasts:
            continue
        slope = median(x for x, _, _ in contrasts)
        agreed = [(p, q) for x, p, q in contrasts if abs(x-slope) <= .60*abs(slope)]
        if len(agreed)*3 < len(contrasts)*2:
            return None
        votes[a, b] = slope
        for p, q in agreed:
            support[a].add(p)
            support[b].add(q)
    if not votes:
        return None
    slope = median(votes.values())
    # A conflicting session cannot be outvoted by many near-identical frames.
    if abs(slope) < 1.e-6 or any(abs(x-slope) > .60*abs(slope) for x in votes.values()):
        return None
    groups = len(support)
    effective = groups
    for group in support:
        rest = [v for pair, v in votes.items() if group not in pair]
        if not rest:
            # All contrasts depend on one session, like a single pair.
            effective = 2
        elif abs(median(rest)-slope) > .35*abs(slope):
            return None
    return dict(slope=slope, groups=groups, pairs=len(votes),
                weight=.30*(effective-1)/(effective+1),
                support={g: [list(p) for p in sorted(support[g])] for g in sorted(support)})


def learn(records, exclude=None):
    """Estimate JSON-safe slopes excluding the entire target session.

    Per-pair deviations above 60% and leave-one-session deviations above
    35% are instability checks. Two independent groups get a 10% blend,
    three get 15%, and even many cannot reach 30%. These are heuristics.
    """
    modes = _samples(records, group_id({"group": exclude}))
    result = {}
    for name in sorted(modes):
        profile = _profile(modes[name])
        if profile is not None:
            result[name] = profile
    return result


def _covered(support, pose):
    # Require a matched pair that brackets this particular smile. Disjoint
    # camera ranges must not create an artificial interpolation interval.
    nearby = [(g, p) for g, poses in support.items() for p in poses if _near(pose, p)]
    return any(a != b and abs(p[0]-q[0]) >= _SPAN-1.e-10 and _near(p, q)
               and min(p[0], q[0]) <= pose[0] <= max(p[0], q[0])
               for (a, p), (b, q) in combinations(nearby, 2))


def adjust(profile, record):
    """Return a copy of the local values. Never activate a missing or zero mode."""
    values = dict(record["values"])
    group = group_id(record)
    if not profile or group == "unknown" or (pose := _pose(record)) is None:
        return values
    for name, current in values.items():
        prior = profile.get(name)
        if not prior or prior.get("groups", 0) < 2 or not 0. < abs(current) <= 1.:
            continue
        support = prior.get("support", {})
        if group in support or not _covered(support, pose):
            continue
        target = prior["slope"]*pose[0]
        if not isfinite(target) or target*current <= 0.:
            continue
        # Bound the relative step even if a serialized weight has changed.
        weight = max(0., min(.30, prior["weight"]))
        ratio = max(.50, min(1.50, target/current))
        value = current*(1.+weight*(ratio-1.))
        values[name] = max(-1., min(1., value))
    return values


# Separate from the smile model. All five modes use positive for upward
# movement. Each edge is one affine fit, read in either direction.
_EDGES = (("lower", "malar"), ("malar", "buccal"), ("buccal", "alar"),
          ("alar", "rise"), ("buccal", "rise"))


def _level(values, region, side, *, moving=False):
    sides = ("R", "L") if side == "mean" else (side,)
    v = [values.get(f"{region}.{s}") for s in sides]
    if any(x is None or not -1. <= x <= 1. or (moving and x == 0.) for x in v):
        return None
    if min(v) < 0. < max(v):
        return None
    return sum(v)/len(v)


def _edge_samples(records, exclude, *, moving=False):
    by_index = defaultdict(set)
    for row in records:
        group = group_id(row)
        entries = by_index[row["index"]]
        if group in ("unknown", exclude) or (pose := _pose(row)) is None:
            entries.add(None)
            continue
        entries.add((group, pose[1:], row.get("oriented") is True,
                     tuple(sorted(row["values"].items()))))
    samples = defaultdict(lambda: defaultdict(set))
    for entries in by_index.values():
        if len(entries) != 1 or None in entries:
            continue
        group, controls, oriented, items = next(iter(entries))
        values = dict(items)
        for side in (("mean", "R", "L") if oriented else ("mean",)):
            for a, b in _EDGES:
                x = _level(values, a, side, moving=moving)
                y = _level(values, b, side, moving=moving)
                if x is not None and y is not None and x*y >= 0.:
                    # The first coordinate is now the local driver, never smile.
                    samples[f"{a}>{b}.{side}"][group].add(((float(x), *controls), float(y)))
    return samples


def _windows(support):
    """Pairs of actual observations with material motion in both regions."""
    for a, b in combinations(support, 2):
        for (p, u), (q, v) in product(support[a], support[b]):
            if (abs(p[0]-q[0]) >= _SPAN-1.e-10 and abs(u-v) >= .10-1.e-10
                    and (p[0]-q[0])*(u-v) > 0. and _near(p, q)):
                yield a, b, p, u, q, v


def learn_pairs(records, exclude=None):
    """Fit local responses with session-balanced slopes and intercepts.

    The two-group minimum supplies just one contrast. The .20/.10 spans,
    .05 residual tolerance and small blend are heuristics for signed unit
    coefficients. An intercept only interpolates a measured action here.
    It must never be applied as neutral geometry or fill in an unseen action.
    """
    samples = _edge_samples(records, group_id({"group": exclude}))
    result = {}
    for name in sorted(samples):
        fit = _profile(samples[name])
        if not fit or fit["slope"] <= 0.:
            continue
        slope = fit["slope"]
        anchors = {g: sorted((p, y) for p, y in samples[name][g] if list(p) in poses)
                   for g, poses in fit["support"].items()}
        bias = median(median(y-slope*p[0] for p, y in group) for group in anchors.values())
        support = {g: [[list(p), y] for p, y in group if abs(y-slope*p[0]-bias) <= .05]
                   for g, group in anchors.items()}
        used = {g for a, b, *_ in _windows(support) for g in (a, b)}
        if len(used) == fit["groups"]:
            result[name] = dict(fit, intercept=bias, support=support)
    return result


def couple(profile, record):
    """Blend simultaneous, sign-consistent predictions into local evidence.

    Use the original measurements for every edge. Never cascade adjustments.
    Unknown orientation permits only one common gain on two observed sides.
    """
    values = dict(record["values"])
    group = group_id(record)
    if not profile or group == "unknown" or (pose := _pose(record)) is None:
        return values
    gains = defaultdict(list)
    for a, b in _EDGES:
        key = f"{a}>{b}."
        sided = record.get("oriented") is True and any(key+s in profile for s in ("R", "L"))
        for side in (("R", "L") if sided else ("mean",)):
            fit = profile.get(key+side)
            if not fit or group in fit["support"]:
                continue
            x = _level(values, a, side, moving=True)
            y = _level(values, b, side, moving=True)
            if x is None or y is None or x*y <= 0.:
                continue
            if not any(_near(pose, p) and _near(pose, q)
                       and min(p[0], q[0]) <= x <= max(p[0], q[0])
                       and min(u, v) <= y <= max(u, v)
                       for _, _, p, u, q, v in _windows(fit["support"])):
                continue
            slope, bias = fit["slope"], fit["intercept"]
            for region, observed, expected in ((a, x, (y-bias)/slope), (b, y, slope*x+bias)):
                if expected*observed <= 0.:
                    continue
                step = fit["weight"] * (expected/observed-1.)
                if side == "mean":
                    # If one side reaches its physical mode limit, stop both.
                    peak = max(abs(values[f"{region}.{s}"]) for s in ("R", "L"))
                    step = min(step, 1./peak-1.)
                for s in (("R", "L") if side == "mean" else (side,)):
                    gains[f"{region}.{s}"].append(step)
    for name, steps in gains.items():
        if min(steps) < 0. < max(steps):
            continue
        factor = 1.+max(-.10, min(.10, median(steps)))
        values[name] = max(-1., min(1., values[name]*factor))
    return values


def ratios(records, exclude=None):
    """Simultaneous action balance, separate from a response to *change*.

    Nonzero pose residuals can include a systematic binding error. These
    ratios cannot establish a causal effect or predict an unobserved action.
    Use only same-sign bilateral activity repeated in named sessions.
    """
    samples = _edge_samples(records,group_id({"group":exclude}),moving=True)
    out = {}
    for key,groups in sorted(samples.items()):
        if not key.endswith(".mean"):
            continue
        for sign in (1,-1):
            votes, poses = {}, {}
            for group,values in groups.items():
                logs = [log(y/p[0]) for p,y in values if min(sign*p[0],sign*y)>=.18]
                if logs:
                    votes[group] = median(logs)
                    poses[group] = [[list(p),y] for p,y in sorted(values)
                                    if min(sign*p[0],sign*y)>=.18]
            if len(votes)<2 or max(votes.values())-min(votes.values())>log(1.45):
                continue
            name = key.removesuffix(".mean")+("+" if sign>0 else "-")
            out[name] = dict(log_ratio=median(votes.values()),support=sorted(votes),
                             samples={g:poses[g] for g in sorted(poses)})
    return out


def balance(profile, record):
    """Symmetric projection towards an observed ratio, capped at ±8 percent."""
    values = dict(record["values"])
    group = group_id(record)
    if not profile or group=="unknown" or (pose:=_pose(record)) is None:
        return values
    steps = defaultdict(list)
    for a,b in _EDGES:
        x = _level(values,a,"mean",moving=True)
        y = _level(values,b,"mean",moving=True)
        if x is None or y is None or min(abs(x),abs(y))<.18 or x*y<=0.:
            continue
        fit = profile.get(f"{a}>{b}"+("+" if x>0. else "-"))
        if not fit or group in fit["support"] or len(set(fit["support"]))<2:
            continue
        evidence = []
        for g,points in fit["samples"].items():
            matches = [log(y0/p[0]) for p,y0 in points if _near(pose,p)]
            if g in fit["support"] and matches:
                evidence.append(median(matches))
        if len(evidence)<2 or max(evidence)-min(evidence)>log(1.45):
            continue
        e = median(evidence)-log(y/x)
        if not isfinite(e) or abs(e)>log(2.5):
            continue
        steps[a].append(-.14*e)
        steps[b].append(.14*e)
    for mode,v in steps.items():
        if min(v)<0.<max(v):
            continue
        keys = [mode+".R",mode+".L"]
        step = max(-.08,min(.08,median(v),1./max(abs(values[k]) for k in keys)-1.))
        for key in keys:
            values[key] *= 1.+step
    return values
