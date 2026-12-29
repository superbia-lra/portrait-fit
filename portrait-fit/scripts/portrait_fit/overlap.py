"""Conservative crop detection on whole frames, with no persistent descriptors.

The test finds patches related by one uniform scale, translation and optional
horizontal flip. It never uses landmarks, facial identity or predicted geometry.
"""
from hashlib import sha256
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.distance import pdist

from .image_io import decode_photo


def _features(gray):
    points, desc = cv2.SIFT_create(nfeatures=380, contrastThreshold=.035).detectAndCompute(gray, None)
    if desc is None or len(points)<10:
        return None
    return np.array([p.pt for p in points]), desc, np.array(gray.shape[::-1])


def _related(a, b):
    if a is None or b is None:
        return False
    p, desc, shape = a
    q, other, hw = b
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc, other, k=2)
    clean = [(x.queryIdx, x.trainIdx) for x, y in pairs if x.distance < .64*y.distance]
    if len(clean)<10:
        return False
    i, j = np.array(clean).T
    x, y = p[i], q[j]
    dx, dy = pdist(x), pdist(y)
    use = (dx>10) & (dy>10)
    if use.sum()<24:
        return False
    scale = np.median(dy[use]/dx[use])
    shift = y-x*scale
    hits = np.linalg.norm(shift-np.median(shift, axis=0),axis=1) < 2.7
    if hits.sum() < 10 or hits.mean() < .58:
        return False
    # A repeated logo or a timestamp near one corner is insufficient.
    span = np.maximum(np.ptp(x[hits], axis=0)/shape, np.ptp(y[hits], axis=0)/hw)
    return bool(np.min(span)>.22 and np.prod(span)>.11)


class FrameCheck:
    """Use only a checksum-verified local byte snapshot. Discard on return."""
    def __init__(self, root):
        self.root = Path(root)
        self._cache = {}

    def _image(self, row, flip):
        key = (row["sha256"], flip)
        if key not in self._cache:
            ref = row.get("path")
            if not ref or str(ref).startswith(("//", "\\\\")):
                raise ValueError("local frame unavailable")
            p = self.root/ref
            data = p.read_bytes()
            if sha256(data).hexdigest()!=key[0]:
                raise ValueError("frame changed")
            raw, _ = decode_photo(data, {})
            mono = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY)
            factor = min(1., 880./max(mono.shape))
            if factor<1.:
                mono = cv2.resize(mono, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            self._cache[key] = _features(np.ascontiguousarray(mono[:, ::-1] if flip else mono))
        return self._cache[key]

    def compare(self, current, old):
        if not current.get("path") and not old.get("path"):
            # Metadata-only records support hash comparisons only.
            return False
        try:
            a = self._image(old, False)
            b = self._image(current, False)
            if a is None or b is None:
                return None
            return _related(a, b) or _related(a, self._image(current, True))
        except (OSError, ValueError, KeyError, cv2.error):
            return None

