"""Relative checks for a reversible displacement on the mh-head-01 cage (cm).

The contours below are ordered mesh vertex indices, not landmark IDs. They are
specific to head_v1.npz. This is a local guard, not a self-intersection proof.
"""
import numpy as np


# Exposed margins in increasing X, including the shared endpoints.
_LIDS = (
    ([21, 18, 15, 12, 9, 6, 0, 1, 54, 57, 60, 102, 63, 66],
     [21, 24, 27, 1488, 30, 33, 36, 41, 44, 47, 50, 1490, 53, 72, 69, 66]),
    ([2275, 2272, 2311, 2269, 2266, 2263, 2210, 2209, 2215, 2218, 2221, 2224, 2227, 2230],
     [2275, 2278, 2281, 2262, 3604, 2259, 2256, 2253, 2250, 2245, 2242, 2239, 3602, 2236, 2233, 2230]),
)
# First skin row outside each margin. Its incident triangles cover the rim
# and the next skin strip, excluding the socket wall already inside the eye.
_SKIN = (list(range(1407, 1433)) + [1537, 1538], list(range(3524, 3550)) + [3651, 3652])
_LIPS = ([418, 419, 469, 1772, 470, 471, 472, 473, 474, 2654, 2653, 2652, 2651, 3873, 2650, 2604, 2603],
         [437, 475, 481, 487, 493, 2667, 2661, 2655, 2622])
_LIP_BORDERS = (
    [412, 413, 447, 1761, 451, 457, 460, 463, 466, 2647, 2644, 2641, 2636, 3862, 2632, 2598, 2597],
    [405, 406, 480, 486, 492, 2666, 2660, 2591, 2590],
)
_MOUTH_ROWS = ((_LIPS, "lip"), ((_LIP_BORDERS[0], _LIPS[0]), "lip_border"),
               ((_LIPS[1], _LIP_BORDERS[1]), "lip_border"))
_EYE_TOL = .008  # 0.08 mm of additional penetration
_MIN_AREA_RATIO = .20
_MAX_LIP_DEPTH_CHANGE = .12  # relative front/back displacement across the seam


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _normals(p):
    return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


def _triangle_distance(p):
    """Distance to the origin, including contacts between clear vertices."""
    n = _normals(p)
    length = np.linalg.norm(n, axis=1)
    edge = np.roll(p, -1, axis=1) - p
    inside = (_dot(np.cross(p, edge), n[:, None]) >= 0).all(axis=1) & (length > 1e-12)
    plane = abs(_dot(p[:, 0], n)) / np.maximum(length, 1e-12)
    t = np.clip(-_dot(p, edge) / np.maximum(_dot(edge, edge), 1e-24), 0., 1.)
    boundary = np.linalg.norm(p + t[..., None] * edge, axis=2).min(axis=1)
    return np.where(inside, plane, boundary)


def _opposite(row, x, sign):
    """Sample the opposing margin, choosing the tightest opening at folds."""
    edge = np.diff(row, axis=0)
    dx = edge[:, 0]
    if (dx > 0).all():
        return np.column_stack([np.interp(x, row[:, 0], row[:, dim]) for dim in (1, 2)])
    # A fitted corner can already turn back or have a vertical segment.
    # For the lower margin choose the highest Y, for the upper the lowest.
    x = np.clip(x, row[:, 0].min(), row[:, 0].max())[:, None]
    a, b = row[:-1, 0], row[1:, 0]
    spans = (np.minimum(a, b) <= x) & (x <= np.maximum(a, b))
    t = (x - a) / np.where(dx == 0., 1., dx)
    t[:, dx == 0.] = sign * edge[dx == 0., 1] > 0
    y = row[:-1, 1] + t * edge[:, 1]
    i = np.where(spans, sign * y, -np.inf).argmax(axis=1)
    return row[i, 1:] + t[np.arange(len(x)), i, None] * edge[i, 1:]


def _gaps(upper, lower):
    # Evaluate every original knot against the opposite contour. Resampling
    # both sides would silently discard one height at a repeated X.
    a = upper[:, 1:] - _opposite(lower, upper[:, 0], 1.)
    b = _opposite(upper, lower[:, 0], -1.) - lower[:, 1:]
    return np.concatenate((a, b)).T


def _contour_issues(base, edited, rows, kind):
    old = [base[row] for row in rows]
    new = [edited[row] for row in rows]
    problems = set()
    for a, b in zip(old, new):
        before, after = np.diff(a[:, 0]), np.diff(b[:, 0])
        if np.any((before > 0) & (after <= 0)) or np.any(after < np.minimum(before, 0.) - 1e-8):
            problems.add(kind + "_order")
    gap, depth = _gaps(*old)
    next_gap, next_depth = _gaps(*new)
    if np.any(next_gap < np.minimum(gap, .15 * gap) - 1e-8):
        problems.add(kind + "_seam")
    if kind == "lip" and np.any(abs(next_depth - depth) > _MAX_LIP_DEPTH_CHANGE):
        problems.add("lip_depth")
    return problems


def _pose_issues(head, base, edited, tri, eyes, moved):
    problems = set()
    after = head.surface_issues(edited)
    if any(after.values()):
        before = head.surface_issues(base)
        problems.update(key for key, count in after.items() if count > before[key])

    old, new = _normals(base[tri]), _normals(edited[tri])
    area = np.linalg.norm(old, axis=1)
    if np.any((_dot(old, new) <= 0.) & (area > 1e-12)):
        problems.add("triangle_flip")
    if np.any(np.linalg.norm(new, axis=1) < _MIN_AREA_RATIO * area):
        problems.add("triangle_area")

    for rows, (center, surface, vertices) in zip(_LIDS, eyes):
        if len(surface):
            # A deeper existing contact on the same triangle must not conceal
            # a new contact at another vertex.
            def distances(mesh):
                return np.concatenate((_triangle_distance(mesh[surface] - center),
                                       np.linalg.norm(mesh[vertices] - center, axis=1)))
            previous, current = distances(base), distances(edited)
            if np.any(current + _EYE_TOL < np.minimum(previous, head.eye_radius)):
                problems.add("eye_penetration")
        if moved[rows[0]].any() or moved[rows[1]].any():
            problems.update(_contour_issues(base, edited, rows, "lid"))
    for rows, kind in _MOUTH_ROWS:
        if moved[rows[0]].any() or moved[rows[1]].any():
            problems.update(_contour_issues(base, edited, rows, kind))
    return problems


def issues(head, beta, delta, expressions=()) -> list[str]:
    """Return stable reason codes for new defects in neutral or supplied poses.

    delta is a shared (N, 3) offset in model centimetres. An expression may
    be a single control vector or an iterable of vectors. No mesh is mutated.
    """
    try:
        beta = np.asarray(beta, dtype=float)
        delta = np.asarray(delta, dtype=float)
        poses = np.asarray(tuple(expressions), dtype=float)
    except (TypeError, ValueError, OverflowError):
        return ["invalid_input"]
    if poses.shape == (len(head.dE),):
        poses = poses[None]
    if (delta.shape != head.V.shape or beta.shape != (len(head.dV),)
            or (poses.shape != (0,) and (poses.ndim != 2 or poses.shape[1] != len(head.dE)))
            or not all(np.isfinite(a).all() for a in (beta, delta, poses))):
        return ["invalid_input"]
    moved = np.any(delta != 0., axis=1)
    if not moved.any():
        return []

    # Reuse the active topology and eye centres for all requested poses.
    f = head.F[moved[head.F].any(axis=1)]
    tri = np.concatenate((f[:, [0, 1, 2]], f[:, [0, 2, 3]]))
    eyes = []
    for center, row in zip(head.eye_centers(beta), _SKIN):
        surface = tri[np.isin(tri, row).any(axis=1)]
        eyes.append((center, surface, np.unique(surface)))
    problems = set()
    for expression in (None, *poses):
        base = head.deform(beta, expression)
        edited = base + delta
        if not np.isfinite(edited).all():
            return ["invalid_input"]
        problems.update(_pose_issues(head, base, edited, tri, eyes, moved))
    return sorted(problems)


def safe_step(head, beta, delta, expressions=()) -> bool:
    """Whether a candidate can be applied to the neutral and all specified poses."""
    return not issues(head, beta, delta, expressions)
