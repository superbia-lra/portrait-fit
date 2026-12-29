"""Localize CC0 Anny face units on a particular posed mh-head-01 cage.

Units are directions only. The centimetre budgets here are deliberately
smaller than full authored actions. Measure spread along the skin surface.
"""
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np

from .detail_guard import _LIDS, _LIPS, _LIP_BORDERS

FILE = Path(__file__).resolve().parents[2] / "assets" / "face_units_v1.npz"
_SHA = "837793b9e35989d5ef6c38218a49cfb493d1b8d65f54f1722cc76a7b2e2531f9"
_FOLD = ((1556, 1485, 1731, 1740, 1668, 376), (3669, 3599, 3834, 3843, 3775, 2561))
_PATCH = (
    ((118, 101, 36, 116), (50, 205, 187, 123), (98, 129, 64, 48), (61, 78)),
    ((347, 330, 266, 345), (280, 425, 411, 352), (327, 358, 294, 278), (291, 308)),
)


def load_units(head, path=None):
    data = Path(path or FILE).read_bytes()
    if hashlib.sha256(data).hexdigest() != _SHA:
        raise ValueError("表情方向数据校验失败")
    with np.load(BytesIO(data), allow_pickle=False) as z:
        d = z["offsets_cm"].astype(float)
        if (str(z["topology"]) != head.fingerprint or d.shape != (16, *head.V.shape)
                or not np.isfinite(d).all()):
            raise ValueError("表情方向与当前拓扑不符")
        return dict(zip(z["names"].tolist(), d, strict=True))


def _normals(h, v):
    n = np.zeros_like(v)
    p = v[h.F]
    q = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    for col in h.F.T:
        np.add.at(n, col, q)
    return n / np.maximum(1.e-8, np.linalg.norm(n, axis=1, keepdims=True))


def _limit(d, amplitude):
    norm = np.linalg.norm(d, axis=1)
    d = d * (amplitude / max(1.e-6, float(norm.max())))
    d[norm < 1.e-5] = 0.
    return d


def directions(h, beta, v):
    # Blender can verify the asset with only NumPy. SciPy is a solver dependency.
    from scipy.sparse import csr_matrix
    from .mimic import _band
    units = load_units(h)
    n = _normals(h, v)
    i = h.F.ravel()
    j = np.roll(h.F, -1, axis=1).ravel()
    graph = csr_matrix((np.linalg.norm(v[i]-v[j], axis=1), (i,j)), shape=(len(v),len(v)))

    def seeds(ids):
        return np.unique(h.tri[np.isin(h.ids, ids)[:, None] & (h.bary > .015)])

    def band(ids, radius):
        return _band(graph, seeds(ids), radius)

    eyes = [k for pair in _LIDS for rim in pair for k in rim]
    lips = _LIPS[0] + _LIPS[1]
    skin = (1. - _band(graph, eyes, 1.46)) * (1. - _band(graph, lips, 1.04))
    cheek = skin * (1. - band(h.ids[np.isin(h.roles, ("lip", "nose", "bridge"))], 1.12))
    fixed = 1. - band((0, 13, 14, 17), 1.48)
    modes = {}
    for k, (word, label, sign) in enumerate((("Right", ".R", -1.), ("Left", ".L", 1.))):
        side = np.clip(sign*v[:, 0]/1.34, 0., 1.)
        high, low, ala, mouth = _PATCH[k]
        upper, lower = _LIDS[k]
        frac = (v[:,0] - v[upper[0],0]) / (v[upper[-1],0] - v[upper[0],0])
        arc = np.clip(4.*frac*(1.-frac), 0., 1.) ** .68
        # Follow the tangent of the fitted eye, preserving separation at the
        # canthi. The opposite rim cannot be reached across the eye opening.
        r = v - h.eye_centers(beta)[k]
        for key, rim, other, raw, cap in (
            ("upper", upper, lower, units["eyeWide"+word]-.24*units["eyeBlink"+word], .094),
            ("lower", lower, upper, units["eyeSquint"+word], .087),
        ):
            d = np.zeros_like(v)
            w = _band(graph, rim[1:-1], 1.58) * (1.-_band(graph, other, .56))
            d[:,1] = side * arc * w * np.maximum(0.,raw[:,1])
            d[:,2] = (-d[:,1] * r[:,1] / np.maximum(.6, r[:,2])
                      * np.clip((r[:,2]-.26)/.67,0.,1.))
            modes[key+label] = _limit(d, cap)

        # The malar and lower patches share a continuous falloff rather than
        # imposing a single translation from the lid to the mouth corner.
        a, b = band(high, 2.62), band(low, 2.76)
        weights = side * cheek / np.maximum(1., a+b)
        for key, patch, raw in (
            ("malar", a, units["cheekSquint"+word]),
            ("buccal", b, .64*units["cheekSquint"+word] + .36*units["mouthSmile"+word]),
        ):
            d = np.zeros_like(v)
            d[:,1] = weights * patch * np.maximum(0., raw[:,1])
            if key == "malar":
                # Keep the unit's lateral vector along the cheekbone. Fade
                # out towards the infraorbital hollow and lower cheek so
                # these can descend independently of the malar crest.
                w = band((high[0],high[2],high[3]),2.08)
                w *= 1.-.75*band((*low,high[1]),1.30)
                d[:,1] *= w
                d[:,0] = .60*d[:,1]*raw[:,0]/np.maximum(.18,raw[:,1])
            modes[key+label] = _limit(d, .128)

        # Only skin glide is observed here. A single image cannot supply a
        # crease depth. Carry the measured alar slip down an exterior strip.
        w = np.maximum(band(ala, 1.36), .84*_band(graph, _FOLD[k], 1.32))
        raw = .70*units["noseSneer"+word] + .30*units["mouthUpperUp"+word]
        raw[:,2] = 0.
        raw[:,0] *= .42
        raw[:,1] = np.maximum(raw[:,1], .13*_band(graph, _FOLD[k], 1.52))
        glide = raw - n*np.sum(raw*n, axis=1, keepdims=True)
        modes["alar"+label] = _limit((side*skin*w)[:,None] * glide, .093)

        w = side * fixed * band(mouth, 2.73)
        rise = np.zeros_like(v)
        width = np.zeros_like(v)
        rise[:,1] = w * np.maximum(0.,units["mouthSmile"+word][:,1])
        width[:,0] = sign * w * np.maximum(0.,sign*units["mouthStretch"+word][:,0])
        modes["rise"+label] = _limit(rise, .138)
        modes["width"+label] = _limit(width, .132)
    # Changes in outer vermilion height must not open a seam or turn a
    # commissure. The central rows wrap around the existing lip surface.
    for name, border, cap in zip(("upperLip","lowerLip"),_LIP_BORDERS,(.104,.130)):
        d = np.zeros_like(v)
        w = _band(graph,border[1:-1],1.58)
        w *= 1.-_band(graph,lips,.82)
        w *= 1.-band((61,291,78,308),1.14)
        d[:,1] = w
        modes[name] = _limit(d,cap)
    return modes
