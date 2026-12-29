"""Geodesic masks on mh-head-01 and optional, signed volume brushes.

Only the masks are shared with the automatic fit. The normal directions
and the amplitudes in sculpt() are for explicit editing in Blender.
"""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .detail_guard import _LIDS, _LIPS, _LIP_BORDERS
from .head import load_head


# Zero-based cage vertices on the negative-X half, kernel radius and
# displacement per unit slider in cm. The cheek seeds include the transition
# from the outside of the nasal wing down to the lower cheek.
_PATCHES = {
    "orbital": ((139, 140, 141), 1.6, .05),
    "malar": ((1543, 892, 1470), 3.4, .12),
    "buccal": ((1699, 1711, 1560, 1561, 1557), 3.1, .12),
    "chin_pad": ((1572,), 2.3, .09),
}


def _fade(t):
    u = np.clip(t, 0., 1.)
    return u*u*(3.-2.*u)


@lru_cache(maxsize=1)
def _reference():
    """Build once from the original cage, even if first called on an edit."""
    h = load_head()
    v, f = h.V, h.F
    n = len(v)
    error, mirror = cKDTree(v).query(v * [-1., 1., 1.])
    if error.max() > 1.e-5 or not np.array_equal(mirror[mirror], np.arange(n)):
        raise ValueError("软组织分区需要可镜像的标准头模")

    # A closed, consistently wound quad cage contributes both directions
    # of each edge. Do not add diagonals or jump across adjacent skin folds.
    i, j = f.ravel(), np.roll(f, -1, axis=1).ravel()
    length = np.linalg.norm(v[i] - v[j], axis=1)
    graph = csr_matrix((length, (i, j)), shape=(n, n))
    smooth = csr_matrix((1./np.bincount(i)[i], (i, j)), shape=(n, n))

    def distance(seeds):
        return dijkstra(graph, indices=np.asarray(seeds), min_only=True)

    def attachments(roles):
        vertices = h.tri[np.isin(h.roles, roles)].ravel()
        return np.unique(np.r_[vertices, mirror[vertices]])

    lids = distance(np.unique(np.concatenate(_LIDS[0] + _LIDS[1])))
    lips = distance(np.unique(np.concatenate(_LIPS + _LIP_BORDERS + (attachments(["lip"]),))))
    nose = distance(attachments(["nose", "bridge"]))
    margin = _fade((lips-.5)/.5) * _fade((nose-.4)/.7)
    # Keep the middle of the nose fixed between its sparse attachments.
    lateral = _fade((np.abs(v[:, 0])-1.68)/.8)
    fields = []
    for name, (seeds, radius, _) in _PATCHES.items():
        t = np.minimum(1., distance(seeds)/radius)
        w = (1.-t)**4 * (1.+4.*t)
        for _ in range(4):
            w = .60*w + .40*(smooth @ w)
        w = np.maximum(w, w[mirror]) * margin
        if name != "chin_pad":
            w *= lateral
        # Separate the two brushes below the eye. The larger malar motion
        # must taper sooner to avoid a crease when both sliders are positive.
        w *= _fade((lids-.5)/.5) if name == "orbital" else _fade((lids-1.)/1.1)
        w = np.minimum(w, w[mirror])
        w /= w.max()
        w[w < .001] = 0.
        # A fade to zero at the eyelid can otherwise leave a tiny isolated
        # patch on the socket wall. Only retain skin connected to a seed.
        active = w > 0.
        _, labels = connected_components(graph[active][:, active], directed=False)
        roots = np.isin(np.flatnonzero(active), [seeds[0], mirror[seeds[0]]])
        w[active] *= np.isin(labels, labels[roots])
        fields.append(w)
    fields = np.stack(fields)
    # Leave a rounding margin so even the sum of four weights is <= 1.
    fields /= np.maximum(1., fields.sum(0) + 1.e-15)
    fields.setflags(write=False)
    return h, fields


def _checked(h):
    standard, fields = _reference()
    if (h.fingerprint != standard.fingerprint or h.V.shape != standard.V.shape
            or not np.array_equal(h.F, standard.F)):
        raise ValueError("软组织分区与当前头模不相容")
    return fields


def weights(h):
    """Return independent nonnegative symmetric masks in fixed vertex order."""
    return {name: w.copy() for name, w in zip(_PATCHES, _checked(h))}


def sculpt(h, beta):
    """Manual +1 slider offsets in cm along the current neutral's normals."""
    fields = _checked(h)
    v, f = h.deform(beta), h.F
    # Cross the two diagonals for area-weighted normals without favoring
    # either of the two possible triangulations of a quad.
    faces = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 1]])
    normals = np.zeros_like(v)
    for column in f.T:
        np.add.at(normals, column, faces)
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(lengths).all() or np.any((lengths < 1.e-12) & fields.any(axis=0)):
        raise ValueError("无法计算软组织表面法线")
    normals /= np.maximum(lengths, 1.e-12)[:, None]
    return {name: (w * _PATCHES[name][2])[:, None] * normals
            for name, w in zip(_PATCHES, fields)}
