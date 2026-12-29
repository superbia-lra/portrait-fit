"""Relative strain and crease checks for one soft-tissue increment in cm.

The caller supplies a head that already includes all accepted displacement
layers. The neutral shape and each expression use their own starting surface.
These local tests do not establish global freedom from self-intersections.
"""
import numpy as np

from . import detail_guard
from .surface import _topology


_CODES = (
    "invalid_input", "reversed_quads", "closed_lids", "inverted_lips",
    "triangle_flip", "triangle_area", "eye_penetration", "lid_order",
    "lid_seam", "lip_order", "lip_seam", "lip_depth", "lip_border_order",
    "lip_border_seam", "shear", "crease",
)
_MIN_STRETCH = .70
_MAX_STRETCH = 1.40
_MAX_CREASE_GAIN = np.deg2rad(20.)


def _patch(h, moved):
    """Keep both sides of every affected hinge, including stationary faces."""
    tri, _, pairs = _topology(h.F.astype(np.int32, copy=False).tobytes(), len(h.V))
    active = moved[tri[:, 0]] | moved[tri[:, 1]] | moved[tri[:, 2]]
    pairs = pairs[active[pairs[:, 0]] | active[pairs[:, 1]]]
    keep = active.copy()
    keep[pairs.ravel()] = True
    local = np.cumsum(keep) - 1
    return tri[keep], local[pairs], active[keep]


def _metrics(points, pairs):
    a, b, c = points.transpose(1, 0, 2)
    u, v = b - a, c - a
    dot = detail_guard._dot
    gram = np.stack((dot(u, u), dot(u, v), dot(v, v)))
    n = np.cross(u, v)
    length = np.sqrt(dot(n, n))
    n /= np.maximum(length, 1.e-12)[:, None]
    left, right = pairs.T
    angle = np.arccos(np.clip(dot(n[left], n[right]), -1., 1.))
    return gram, angle


def _negative_direction(matrix):
    # A symmetric 2x2 form has a negative direction if any principal minor
    # is negative. This also catches shear when edge lengths look plausible.
    a, b, c = matrix
    return (a < 0.) | (c < 0.) | (a * c < b * b)


def issues(h, beta, delta, expressions=()) -> dict[str, int]:
    """Return detail-guard flags and worst per-pose triangle/hinge counts.

    Expressions may be a single control vector or an iterable of vectors.
    A zero in every field means the increment passed all checks.
    """
    result = dict.fromkeys(_CODES, 0)
    try:
        poses = np.asarray(tuple(expressions), dtype=float)
        if poses.shape == (len(h.dE),):
            poses = poses[None]
        delta = np.asarray(delta, dtype=float)
        with np.errstate(over="raise", invalid="raise"):
            for code in detail_guard.issues(h, beta, delta, poses):
                result[code] = 1
            if result["invalid_input"] or not np.any(delta):
                return result

            tri, pairs, active = _patch(h, np.any(delta != 0., axis=1))
            change = delta[tri]
            for pose in (None, *poses):
                base = h.deform(beta, pose)[tri]
                old, before = _metrics(base, pairs)
                new, after = _metrics(base + change, pairs)
                # Bound the squared length ratio along every tangent direction.
                # Two positive-semidefinite tests avoid per-triangle SVDs.
                short = _negative_direction(new - _MIN_STRETCH**2 * old)
                long = _negative_direction(_MAX_STRETCH**2 * old - new)
                shear = np.count_nonzero(active & (short | long))
                crease = np.count_nonzero(after - before > _MAX_CREASE_GAIN)
                result["shear"] = max(result["shear"], int(shear))
                result["crease"] = max(result["crease"], int(crease))
    except (TypeError, ValueError, OverflowError, FloatingPointError):
        result["invalid_input"] = 1
    return result


def safe_step(h, beta, delta, expressions=()) -> bool:
    """Whether the new increment is safe in neutral and every supplied pose."""
    return not any(issues(h, beta, delta, expressions).values())
