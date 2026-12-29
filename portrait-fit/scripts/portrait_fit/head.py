"""A small linear identity/expression model with checked surface attachments."""
from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np

HEAD_PATH = Path(__file__).resolve().parents[2] / "assets" / "head_v1.npz"
HEAD_ID = "mh-head-01"


def fingerprint(data):
    """Canonical array digest covers weights, vertex order and all mesh bindings."""
    h = hashlib.sha256()
    for key in sorted(set(data) - {"fingerprint"}):
        a = np.ascontiguousarray(data[key])
        h.update(repr((key, a.shape, a.dtype.str)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Head:
    V: np.ndarray
    F: np.ndarray
    dV: np.ndarray
    dE: np.ndarray
    eyes: np.ndarray
    d_eyes: np.ndarray
    eye_radius: float
    shape_names: tuple
    expression_names: tuple
    ids: np.ndarray
    roles: np.ndarray
    confidence: np.ndarray
    tri: np.ndarray
    bary: np.ndarray
    fingerprint: str

    def anchors(self, vertices):
        return np.einsum("...ijk,ij->...ik", vertices[..., self.tri, :], self.bary)

    @property
    def L(self):
        return self.anchors(self.V)

    @property
    def dL(self):
        return self.anchors(self.dV)

    @property
    def dEL(self):
        return self.anchors(self.dE)

    @staticmethod
    def _delta(x, directions):
        x = np.asarray(x, dtype=float)
        if x.shape != (len(directions),) or not np.all(np.isfinite(x)):
            raise ValueError("Malformed or non-finite control vector")
        return np.einsum("i,ijk->jk", x, directions)

    def deform(self, beta, expression=None):
        result = self.V + self._delta(beta, self.dV)
        if expression is not None:
            result += self._delta(expression, self.dE)
        return result

    def eye_centers(self, beta):
        return self.eyes + self._delta(beta, self.d_eyes)

    def surface_issues(self, vertices):
        """Neutral geometry sanity checks only, not a self-intersection proof."""
        def normals(v):
            f = self.F
            return np.cross(v[f[:,2]]-v[f[:,0]], v[f[:,3]]-v[f[:,1]])
        if vertices.shape != self.V.shape or not np.isfinite(vertices).all():
            raise ValueError("invalid_neutral_geometry")
        reversal = np.sum(normals(self.V)*normals(vertices),axis=1) <= 0.
        y = dict(zip(self.ids, self.anchors(vertices)[:,1]))
        return dict(reversed_quads=int(reversal.sum()),
                    closed_lids=int(sum(y[a]-y[b] < .08 for a,b in ((159,145),(386,374)))),
                    inverted_lips=int(y[13] < y[14]))


def load_head(path=HEAD_PATH):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    digest = str(data.pop("fingerprint"))
    if digest != fingerprint(data) or str(data.pop("model_id")) != HEAD_ID:
        raise ValueError("Incompatible head, geometry, control fields or mapping")
    for k in ("shape_names", "expression_names"):
        data[k] = tuple(data[k].tolist())
    data["eye_radius"] = float(data["eye_radius"])
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            if value.dtype.kind == "f":
                if not np.all(np.isfinite(value)):
                    raise ValueError("Non-finite head data")
                data[key] = value.astype(np.float64)
            data[key].setflags(write=False)
    head = Head(fingerprint=digest, **data)
    n, m = len(head.V), len(head.ids)
    if not (head.V.shape == (n, 3) and head.F.ndim == 2 and head.F.shape[1] == 4
            and head.tri.shape == head.bary.shape == (m, 3)
            and head.dV.shape == (len(head.shape_names), n, 3)
            and head.dE.shape == (len(head.expression_names), n, 3)
            and head.d_eyes.shape == (len(head.dV), 2, 3) and head.eyes.shape == (2, 3)
            and head.confidence.shape == head.roles.shape == (m,)
            and (head.confidence > 0).all() and (head.confidence <= 1).all()
            and np.allclose(head.bary.sum(1), 1) and np.min(head.bary) >= 0
            and len(np.unique(head.ids)) == m and 0 <= np.min(head.ids) <= np.max(head.ids) < 468
            and all(x.dtype.kind in "iu" and x.min() >= 0 and x.max() < n for x in (head.F, head.tri))):
        raise ValueError("Invalid head dimensions or surface correspondence")
    return head

