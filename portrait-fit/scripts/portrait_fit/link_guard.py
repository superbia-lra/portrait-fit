"""Relative safety checks for independent expression controls in model cm.

All candidates use the same pre-link photo surface. The finite slider samples
and local contact tests are not a continuous or global collision guarantee.
"""
from collections.abc import Mapping
from itertools import product

import numpy as np

from . import detail_guard, mimic, motion, tissue_guard


_REGIONS = ("eyes", "fold", "cheek", "mouth")
_LIMIT = .20
_ERRORS = (AttributeError, TypeError, KeyError, IndexError, ValueError,
           OverflowError, FloatingPointError)


def _array(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Invalid link control or field")
    return a.astype(float, copy=False)


def _snapshot(h, beta, view):
    beta = _array(beta, (len(h.dV),))
    expression = _array(view["expression"], (len(h.dE),))
    base = h.deform(beta, expression) + mimic.offset(h, view) + motion.offset(h, view)
    centers = h.eye_centers(beta)
    if not np.isfinite(base).all() or not np.isfinite(centers).all():
        raise ValueError("Invalid pre-link surface")
    return base, centers


def _samples(n):
    # Corners, edge/face midpoints and mixed half/full settings. Also cover
    # quarter and three-quarter strength along each subset's common slider.
    for weights in product((1., 0., .5), repeat=n):
        if any(weights):
            yield weights
    for mask in product((0., 1.), repeat=n):
        if any(mask):
            for level in (.25, .75):
                yield tuple(level * on for on in mask)


def _prepare(h, base, centers, moved):
    # The union of the support patches and both sides of their hinges is
    # constant for every setting. Only the edited side needs recomputing.
    tri, pairs, active = tissue_guard._patch(h, moved)
    local = tri[active]
    gram, angles = tissue_guard._metrics(base[tri], pairs)
    minimum = tissue_guard._MIN_STRETCH**2 * gram
    maximum = tissue_guard._MAX_STRETCH**2 * gram
    eyes = []
    for center, row in zip(centers, detail_guard._SKIN):
        surface = local[np.isin(local, row).any(axis=1)]
        eyes.append((center, surface, np.unique(surface)))

    # The legacy surface summary counts defects. If any already exist, do
    # not let healing one side pay for a new defect on the opposite side.
    old = h.surface_issues(base)
    if old["reversed_quads"]:
        f = h.F[moved[h.F].any(axis=1)]

        def normals(v):
            return np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 1]])

        ref = normals(h.V)
        healthy = detail_guard._dot(ref, normals(base)) > 0.
    if old["closed_lids"] or old["inverted_lips"]:
        clean = dict(zip(h.ids, h.anchors(base)[:, 1]))

    def check(edited):
        problems = detail_guard._pose_issues(h, base, edited, local, eyes, moved)
        if old["reversed_quads"] and np.any(healthy & (detail_guard._dot(ref, normals(edited)) <= 0.)):
            problems.add("reversed_quads")
        if old["closed_lids"] or old["inverted_lips"]:
            y = dict(zip(h.ids, h.anchors(edited)[:, 1]))
            for a, b, limit, code in ((159, 145, .08, "closed_lids"),
                                      (386, 374, .08, "closed_lids"),
                                      (13, 14, 0., "inverted_lips")):
                if y[a] - y[b] < min(limit, clean[a] - clean[b]) - 1.e-8:
                    problems.add(code)

        new, after = tissue_guard._metrics(edited[tri], pairs)
        short = tissue_guard._negative_direction(new - minimum)
        long = tissue_guard._negative_direction(maximum - new)
        if np.any(active & (short | long)):
            problems.add("shear")
        if np.any(after - angles > tissue_guard._MAX_CREASE_GAIN):
            problems.add("crease")
        return problems

    return check


def _check(h, beta, view, parts, *, single=False, early=False):
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            base, centers = _snapshot(h, beta, view)
            if single:
                fields = [_array(parts, h.V.shape)]
            else:
                if not isinstance(parts, Mapping) or set(parts).difference(_REGIONS):
                    return ["invalid_input"]
                fields = [_array(parts[k], h.V.shape) for k in _REGIONS if k in parts]
                if any(not np.any(d) for d in fields):
                    return ["invalid_input"]
            if not fields or (single and not np.any(fields[0])):
                return []
            stack = np.stack(fields)
            moved = np.any(stack != 0., axis=(0, 2))
            check = _prepare(h, base, centers, moved)
            problems = set()
            trials = fields if single else (np.einsum("i,ijk->jk", w, stack)
                                             for w in _samples(len(fields)))
            for delta in trials:
                if np.any(detail_guard._dot(delta, delta) > _LIMIT**2 + 1.e-12):
                    problems.add("displacement_limit")
                else:
                    problems.update(check(base + delta))
                if early and problems:
                    break
            return sorted(problems)
    except _ERRORS:
        return ["invalid_input"]


def issues(h, beta, view, parts) -> list[str]:
    """Return stable defect codes across the switch and slider samples."""
    return _check(h, beta, view, parts)


def safe(h, beta, view, parts) -> bool:
    """Check all nonempty switch combinations, including partial strengths."""
    return not _check(h, beta, view, parts, early=True)


def step(h, beta, view, delta) -> bool:
    """Check one exact total increment during a solve, without resampling."""
    return not _check(h, beta, view, delta, single=True, early=True)
