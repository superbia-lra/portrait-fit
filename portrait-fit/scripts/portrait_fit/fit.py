"""Multi-view, robust fitting of a symmetric neutral head.

One camera and local expression per image, a single shared identity vector.
The align entry point has no writable identity parameters and filters evidence
before initialization, deduplication, scale estimation and correspondence search.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from time import monotonic

import cv2
import numpy as np
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

from .camera import initial_pose, intrinsics, project
from .head import load_head
from .numerical import Block, MAX_NFEV, POSE_HI, POSE_LO, check_time, solve, unpack
from .surface import contour_contacts, visible


FOCAL_SCALES = (.85, 1.4, 2.4)
REGION_MASS = dict(corner=7., lid=14., brow=4., bridge=4., nose=8.,
                   lip=11., chin=5., outline=10., cheek=6., forehead=3.)
GAIN_TOL = .002
MESH_TOL = .006  # RMS vertex displacement, in template units
STABLE_ROUNDS = 3


@dataclass
class Observation:
    index: int
    group: str
    K0: np.ndarray
    xy: np.ndarray
    weights: np.ndarray
    sigma: float
    seeds: list
    best: np.ndarray
    prior: float = 1.


def _yaw(R, t):
    eye = -R.T @ t
    return float(np.rad2deg(np.arctan2(eye[0], eye[2])))


def _read(row, head, allowed):
    """Index individual permitted ids, including when the input is a lazy reader."""
    xy = np.full((len(head.ids), 2), np.nan)
    weights = np.zeros(len(xy))
    for j in allowed:
        i = int(head.ids[j])
        w = float(row["weights"][i])
        if not np.isfinite(w) or w <= 0:
            continue
        p = np.asarray(row["xy"][i], float)
        if p.shape == (2,) and np.isfinite(p).all():
            xy[j], weights[j] = p, min(1., w)
    return xy, weights


def _pose(R, t, ratio):
    return np.r_[cv2.Rodrigues(R)[0].ravel(), np.ravel(t), np.log(ratio), np.zeros(5)]


def _seeds(points, xy, K0, sigma, focal_scales, camera):
    if camera is not None:
        R, t = np.asarray(camera["R"], float), np.asarray(camera["t"], float).ravel()
        project(points, K0, R, t)  # validate the fixed calibration and depth
        p = _pose(R, t, 1.)
        return [p], p
    seeds, costs = [], []
    for scale in focal_scales:
        K = K0.copy()
        K[:2, :2] *= scale / 1.4
        try:
            R, t = initial_pose(points, xy, K)
            if t[2] <= POSE_LO[5] or abs(_yaw(R, t)) > 115:
                raise ValueError("implausible_pose")
            e = np.linalg.norm(project(points, K, R, t) - xy, axis=1) / sigma
            # Trim heavy outliers once for PnP. The subsequent robust objective
            # still includes every eligible, geometrically visible point.
            keep = e <= max(4., 2.8 * np.median(e))
            if 6 <= keep.sum() < len(keep):
                new_R, new_t = initial_pose(points[keep], xy[keep], K)
                new_e = np.linalg.norm(project(points, K, new_R, new_t) - xy, axis=1) / sigma
                if new_t[2] > POSE_LO[5] and np.median(new_e) < np.median(e):
                    R, t, e = new_R, new_t, new_e
            seeds.append(_pose(R, t, scale / 1.4))
            costs.append(np.median(e))
        except (cv2.error, ValueError):
            seeds.append(None)
            costs.append(np.inf)
    if min(costs) > 8.:
        raise ValueError("no_plausible_pose")
    best = seeds[np.argmin(costs)]
    return seeds, best


def _initialize(points, xy, K0, scales, camera):
    if len(points) < 4 or np.linalg.matrix_rank(xy - xy.mean(0)) < 2:
        raise ValueError("insufficient_anchors")
    distances = pdist(points)
    valid = distances > 1.e-6
    scale = np.median(pdist(xy)[valid] / distances[valid])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid_scale")
    sigma = max(1., .245 * scale)
    seeds, best = _seeds(points, xy, K0, sigma, scales, camera)
    return sigma, seeds, best


def _initial_visibility(row, head, vertices, neutral, allowed, K0, scales, camera):
    """Resolve self-occlusion before an eye can influence its own visibility.

    The coarse pose uses no orbital points, contour proxies or held-out roles.
    In particular, an invented far eye must not turn a profile into a frontal
    PnP solution. An outline's contact is searched separately on the live mesh.
    """
    outline = head.roles == "outline"
    if camera is not None:
        R, t = np.asarray(camera["R"], float), np.asarray(camera["t"], float).ravel()
        mask = visible(head, vertices, K0, R, t)
    else:
        orbital = np.isin(head.roles, ("corner", "lid", "brow"))
        xy, weights = _read(row, head, np.flatnonzero(allowed & ~outline & ~orbital))
        active = weights > 0
        if active.sum() < 4:
            # A genuinely sparse, manually located set may have only four
            # anchors including an eye. No independent coarse pose is possible.
            return allowed
        _, seeds, best = _initialize(neutral[active], xy[active], K0, scales, None)
        mask = visible(head, vertices, *unpack(K0, best))
        # Require orbital visibility under every valid focal hypothesis. Near a
        # grazing angle even a small change of focal length can hide a far eye.
        for seed in seeds:
            if seed is not None and seed is not best:
                mask[orbital] &= visible(head, vertices, *unpack(K0, seed))[orbital]
    return allowed & (mask | outline)


def _prepare(rows, head, vertices, roles, scales, cameras, deadline):
    observations, skipped, seen = [], [], set()
    neutral = head.anchors(vertices)
    allowed = np.ones(len(head.ids), bool) if roles is None else np.isin(head.roles, tuple(roles))
    for i, row in enumerate(rows):
        check_time(deadline)
        if row.get("status", "ok") != "ok":
            skipped.append(dict(index=i, reason=row.get("reason") or row["status"]))
            continue
        try:
            w, h = row["width"], row["height"]
            fixed = None if cameras is None else cameras[i]
            K0 = intrinsics(w, h, 1.4*max(w, h)) if fixed is None else np.asarray(fixed["K"], float)
            usable = _initial_visibility(row, head, vertices, neutral, allowed, K0, scales, fixed)
            xy, weights = _read(row, head, np.flatnonzero(usable))
            # Also catch repeated rows supplied directly, without observe().
            keys = {(key, row[key]) for key in ("pixel_hash", "sha256") if row.get(key)}
            keys.add((w, h, xy.tobytes()))
            if seen & keys:
                raise ValueError("duplicate")
            # Cheek/jaw edge proxies are not anatomical correspondences for PnP.
            use = (weights > 0) & (head.roles != "outline")
            sigma, seeds, best = _initialize(neutral[use], xy[use], K0, scales, fixed)
            observations.append(Observation(i, row.get("group") or "unknown", K0, xy,
                                            weights * head.confidence, sigma, seeds, best))
            seen.update(keys)
        except (ValueError, KeyError, IndexError, TypeError, cv2.error) as exc:
            skipped.append(dict(index=i, reason=str(exc)))
    return observations, skipped


def _balance(head, observations):
    """Give each yaw band a budget per region; split by session and then photo."""
    groups, counts = defaultdict(set), Counter()
    bins = []
    for o in observations:
        _, R, t = unpack(o.K0, o.best)
        band = round(_yaw(R, t) / 20.)
        bins.append(band)
        for region in set(head.roles[o.weights > 0]) | {None}:
            groups[band, region].add(o.group)
            counts[band, region, o.group] += 1
    for o, band in zip(observations, bins):
        o.prior = (len(groups[band, None]) * counts[band, None, o.group]) ** -.5
        for region, mass in REGION_MASS.items():
            active = (head.roles == region) & (o.weights > 0)
            if active.any():
                split = len(groups[band, region]) * counts[band, region, o.group]
                o.weights[active] *= mass / (max(2, active.sum()) * split)


class Surface:
    """Compute the linear attachment fields once, changing only moving contacts."""
    def __init__(self, head):
        self.head = head
        self.xyz = head.L
        self.fields = np.concatenate((head.dL, head.dEL), axis=0).transpose(1, 2, 0).copy()

    def block(self, obs, beta, pose):
        head = self.head
        K, R, t = unpack(obs.K0, pose)
        V = head.deform(beta, pose[7:])
        active = obs.weights > 0
        outline = head.roles == "outline"
        ok = active & ~outline & visible(head, V, K, R, t)
        if ok.sum() < 4:
            raise ValueError("insufficient_visible_anchors")
        fields, xyz = self.fields.copy(), self.xyz.copy()
        if np.any(active & outline):
            a, b, w, valid = contour_contacts(head, V, K, R, t, obs.xy)
            ok |= valid & active & outline
            a, b, w = a[valid], b[valid], w[valid, None]
            xyz[valid] = head.V[a]*(1-w) + head.V[b]*w
            for start, delta in ((0, head.dV), (len(beta), head.dE)):
                moved = delta[:, a]*(1-w) + delta[:, b]*w
                fields[valid, :, start:start+len(delta)] = moved.transpose(1, 2, 0)
        return Block(obs.K0, head.ids[ok], xyz[ok], fields[ok], obs.xy[ok],
                     obs.sigma, obs.weights[ok], obs.prior)

    def blocks(self, observations, beta, poses, deadline):
        result = []
        for o, pose in zip(observations, poses):
            check_time(deadline)
            result.append(self.block(o, beta, pose))
        return result


def _views(observations, beta, poses, blocks):
    views = []
    for o, p, block in zip(observations, poses, blocks):
        K, R, t = unpack(o.K0, p)
        points = block.xyz + block.directions @ np.r_[beta, p[7:]]
        error = np.linalg.norm(project(points, K, R, t) - block.xy, axis=1)
        med, p90 = np.percentile(error, [50, 90])
        if not np.isfinite(error).all() or med > 8. * o.sigma or abs(_yaw(R, t)) > 115.:
            raise ValueError("implausible_solution")
        views.append(dict(index=o.index, K=K.tolist(), R=R.tolist(), t=t.tolist(),
                          expression=p[7:].tolist(), yaw=_yaw(R, t), used_ids=block.ids.tolist(),
                          median_px=float(med), p90_px=float(p90), robust_scale_px=o.sigma,
                          large_residual_ids=block.ids[error > 2 * o.sigma].tolist()))
    return views


def _expression_boundary(head, poses):
    low = poses[:, 7:] < POSE_LO[7:] + .0001
    low[:, head.expression_names.index("jaw_open")] = False  # closed is normal
    return low | (poses[:, 7:] > POSE_HI[7:] - .0001)


def _fixed_shape(surface, observations, beta, deadline, *, camera, expression):
    poses = np.stack([o.best for o in observations])
    previous_boundary = np.zeros_like(poses[:, 7:], dtype=bool)
    for release_focal in (False, True):
        if not camera and not expression:
            break
        blocks = surface.blocks(observations, beta, poses, deadline)
        _, poses, _, _ = solve(beta, poses, blocks, deadline, camera=camera, shape=False,
                               expression=expression, focal=release_focal)
        if expression:
            boundary = _expression_boundary(surface.head, poses)
            if np.any(previous_boundary & boundary):
                raise ValueError("repeated_expression_boundary")
            previous_boundary = boundary
    blocks = surface.blocks(observations, beta, poses, deadline)
    return _views(observations, beta, poses, blocks)


def _scales(focal_scales):
    scales = tuple(float(x) for x in focal_scales)
    if not scales or any(not .55 <= x <= 4.2 for x in scales):
        raise ValueError("Expected focal scales in [0.55, 4.2]")
    return scales


def _deadline(timeout):
    if not np.isfinite(timeout):
        raise ValueError("Expected a finite time budget")
    return monotonic() + timeout


def align(rows, beta, *, head=None, roles=None, timeout=120., focal_scales=FOCAL_SCALES):
    """Solve independent cameras and expressions, using only the permitted roles.

    The caller must pass evidence.ALIGN_ROLES for a held-out check. An empty
    role set supplies no observations. Missing/failed indices remain absent.
    """
    deadline = _deadline(timeout)
    head = load_head() if head is None else head
    beta = np.asarray(beta, float)
    vertices = head.deform(beta)
    scales = _scales(focal_scales)
    views = []
    with threadpool_limits(limits=1, user_api="blas"):
        try:
            surface = Surface(head)
            obs, _ = _prepare(rows, head, vertices, roles, scales, None, deadline)
            for o in obs:
                _balance(head, [o])
                try:
                    views.extend(_fixed_shape(surface, [o], beta, deadline, camera=True, expression=True))
                except (ValueError, cv2.error, np.linalg.LinAlgError):
                    continue
            check_time(deadline)
        except TimeoutError:
            return []
    return views


def _relax(previous,old_poses,proposed,new_poses,last_delta):
    """Damp a reversing step. Never hide its raw size or mix opposite Rodrigues charts."""
    delta=proposed-previous
    if (last_delta is None or np.max(np.abs(proposed))>2.999 or
            np.any(np.linalg.norm(new_poses[:,:3]-old_poses[:,:3],axis=1)>np.pi) or
            delta @ last_delta >= -.35*np.linalg.norm(delta)*np.linalg.norm(last_delta)):
        return proposed,new_poses,delta,1.
    return .5*(previous+proposed),.5*(old_poses+new_poses),delta,.5


def _contact_hops(old, new):
    """Mark anchors that jump between distant edges on the reference surface.

    Rigid semantic correspondences have constant rest positions. A moving
    silhouette sample may stay visible but oscillate between distinct edges.
    """
    ids, a, b = np.intersect1d(old.ids,new.ids,return_indices=True)
    moved = np.linalg.norm(old.xyz[a]-new.xyz[b],axis=1) > .80
    return ids[moved].tolist()


def _branch(surface, observations, start, camera, deadline, max_rounds, log):
    head = surface.head
    beta = np.zeros(len(head.dV))
    if any(o.seeds[start] is None for o in observations):
        raise ValueError("missing_pnp_seed")
    poses = np.stack([o.seeds[start] for o in observations])
    blocks = surface.blocks(observations, beta, poses, deadline)
    # Initial neutral estimate with fixed focal lengths and local actions.
    beta, poses, _, _ = solve(beta, poses, blocks, deadline, camera=camera,
                              shape=True, expression=False, focal=False)
    stable = bound_hits = 0
    expression_hits = np.zeros_like(poses[:, 7:], dtype=int)
    # A grazing landmark can alternate between visible and occluded on
    # successive passes. Never resurrect hidden points. When visible again,
    # reduce their influence in proportion to the number of visibility flips.
    flips = [Counter() for _ in observations]
    hops = [Counter() for _ in observations]
    last_delta = None
    log["relaxed_steps"] = 0
    for iteration in range(max_rounds):
        log["rounds"] = iteration + 1
        previous = blocks
        blocks = surface.blocks(observations, beta, poses, deadline)
        for old_block, block, changes, jumps in zip(previous, blocks, flips, hops):
            changes.update(set(old_block.ids) ^ set(block.ids))
            # Allow the initial camera update to move the contour freely.
            if iteration >= 2:
                jumps.update(_contact_hops(old_block,block))
            block.weights /= np.array([1. + changes[i]**2 + max(0,jumps[i]-1)**2 for i in block.ids])
        old, old_poses = beta, poses
        beta, poses, before, after = solve(beta, poses, blocks, deadline, camera=camera,
                                          shape=True, expression=True, focal=True)
        # Compute the objective change on the same observations within a round.
        # A visibility or silhouette change cannot lower it by deleting a point.
        gain = abs(before - after) / max(1., before)
        displacement = np.einsum("i,ijk->jk", beta-old, head.dV)
        rms = float(np.sqrt(np.mean(np.sum(displacement**2, axis=1))))
        log.update(relative_gain=gain, mesh_rms=rms)
        hit = (np.abs(beta) > 2.999).any() or (camera and
               ((poses[:, 6] < POSE_LO[6] + .0001) | (poses[:, 6] > POSE_HI[6] - .0001)).any())
        bound_hits = bound_hits + 1 if hit else 0
        if bound_hits >= STABLE_ROUNDS:
            raise ValueError("repeated_shape_or_focal_boundary")
        at_limit = _expression_boundary(head, poses)
        expression_hits = np.where(at_limit, expression_hits + 1, 0)
        if np.any(expression_hits >= STABLE_ROUNDS):
            raise ValueError("repeated_expression_boundary")
        # All convergence and bound tests use the full proposed step above.
        # Only the state passed to the next visibility update is relaxed.
        if not hit and not np.any(at_limit):
            beta,poses,last_delta,factor = _relax(old,old_poses,beta,poses,last_delta)
            log["relaxed_steps"] += int(factor<1.)
        else:
            last_delta = beta-old
        stable = stable + 1 if gain < GAIN_TOL and rms < MESH_TOL else 0
        if stable >= STABLE_ROUNDS:
            blocks = surface.blocks(observations, beta, poses, deadline)
            views = _views(observations, beta, poses, blocks)
            for view, changes, jumps in zip(views, flips, hops):
                view["visibility_changes"] = {str(k): n for k, n in sorted(changes.items())}
                view["contact_hops"] = {str(k): n for k, n in sorted(jumps.items())}
            neutral = head.deform(beta)
            log["geometry"] = head.surface_issues(neutral)
            if any(log["geometry"].values()):
                raise ValueError("invalid_neutral_geometry")
            xyz = dict(zip(head.ids, head.anchors(neutral)))
            log.update(converged=True, reason="stable", nose_z=float(xyz[1][2]),
                       chin_z=float(xyz[152][2]))
            return beta, poses, blocks, views, log
    raise ValueError("round_budget")


def _select(candidates, head):
    """Rank on common development correspondences and penalize lost coverage."""
    by_view = list(zip(*(candidate[2] for candidate in candidates)))
    common = [set.intersection(*(set(b.ids) for b in blocks)) for blocks in by_view]
    union = [set.union(*(set(b.ids) for b in blocks)) for blocks in by_view]
    for beta, poses, blocks, views, log in candidates:
        score = .5 * (1.05**2) * (beta @ beta)
        for i, (p, b) in enumerate(zip(poses, blocks)):
            keep = np.array([j in common[i] for j in b.ids])
            error = b.evaluate(beta, p)[0].reshape(-1, 2)
            score += .5 * np.sum(error[keep]**2)
            score += b.prior**2 * (len(union[i]) - len(b.ids)) * .5
        log["score"] = float(score)
    chosen = min(candidates, key=lambda c: c[-1]["score"])
    neutral = head.deform(chosen[0])
    for beta, _, _, _, log in candidates:
        log["max_delta"] = float(np.linalg.norm(head.deform(beta) - neutral, axis=1).max())
    return chosen


def _depth_support(head, views):
    """Apply the per-region angular test to inliers, preserving raw evidence."""
    inliers = [(v["yaw"], set(v["used_ids"]).difference(v["large_residual_ids"])) for v in views]
    support = {}
    for region in ("nose", "chin"):
        ids = set(head.ids[head.roles == region])
        yaw = [angle for angle, points in inliers if len(ids & points) >= 2]
        support[region] = (len(yaw) >= 2 and max(yaw) - min(yaw) >= 30
                           and max(map(abs, yaw)) >= 32)
    return support


def fit(rows, *, head=None, timeout=120., max_rounds=12, focal_scales=FOCAL_SCALES,
        cameras=None):
    """Fit development observations, returning only JSON-compatible values.

    For calibrated experiments, cameras is a row-indexed list of K, R, t dicts.
    Those cameras are fixed through every stage, including the generic baseline.
    A failed run never returns an unverified identity or partial fit as a result.
    """
    deadline = _deadline(timeout)
    scales = _scales(focal_scales) if cameras is None else (None,)
    diagnostics = dict(branches=[], max_rounds=max_rounds, stable_rounds=STABLE_ROUNDS,
                       timeout_seconds=float(timeout), max_nfev=MAX_NFEV,
                       gain_tol=GAIN_TOL, mesh_tol=MESH_TOL, depth_supported=False)
    result = dict(method="failed", converged=False, beta=None, views=[], base_views=[],
                  skipped=[], diagnostics=diagnostics)
    head = load_head() if head is None else head
    rows = list(rows)
    if cameras is not None and len(cameras) != len(rows):
        raise ValueError("Expected one fixed camera per row")
    with threadpool_limits(limits=1, user_api="blas"):
        try:
            check_time(deadline)
            surface = Surface(head)
            obs, skipped = _prepare(rows, head, head.V, None, scales, cameras, deadline)
            result["skipped"] = skipped
            beta0 = np.zeros(len(head.dV))
            usable = []
            for o in obs:
                single = replace(o, weights=o.weights.copy())
                _balance(head, [single])
                try:
                    baseline = _fixed_shape(surface, [single], beta0, deadline,
                                            camera=cameras is None, expression=False)
                except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                    skipped.append(dict(index=o.index, reason=str(exc)))
                    continue
                result["base_views"].extend(baseline)
                usable.append(o)
            if not usable:
                diagnostics["reason"] = "no_usable_observations"
                return result
            _balance(head, usable)
            candidates = []
            for j, scale in enumerate(scales):
                log = dict(focal_scale=scale, converged=False, rounds=0,
                           score=None, nose_z=None, chin_z=None, max_delta=None)
                diagnostics["branches"].append(log)
                try:
                    candidate = _branch(surface, usable, j, cameras is None, deadline, max_rounds, log)
                    candidates.append(candidate)
                except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                    log["reason"] = str(exc)
            if not candidates:
                diagnostics["reason"] = "no_converged_branch"
                return result
            beta, _, _, views, selected = _select(candidates, head)
            check_time(deadline)
            for view, base in zip(views, result["base_views"]):
                before, after = set(base["used_ids"]), set(view["used_ids"])
                view.update(lost_ids=sorted(before-after), gained_ids=sorted(after-before))
            depth = _depth_support(head, views)
            diagnostics.update(reason="stable", selected=selected["focal_scale"],
                               depth_by_region=depth, depth_supported=all(depth.values()))
            result.update(method="joint", converged=True, beta=beta.tolist(), views=views)
        except TimeoutError:
            diagnostics["reason"] = "time_budget"
            for branch in diagnostics["branches"]:
                branch.setdefault("reason", "time_budget")
    return result
