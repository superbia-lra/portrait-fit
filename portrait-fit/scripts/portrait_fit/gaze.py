"""Two static iris axes for an already fitted view. No image or solver access."""
import numpy as np

from .camera import project
from .surface import clear_rays


# Subject's right eye, then left. Corners are ordered by increasing model X.
_LIDS = ((33, 133, 159, 145), (362, 263, 386, 374))
_IRIS = (468, 473)
_ANCHORS = [i for side in _LIDS for i in side]
_POINTS = _ANCHORS + list(range(468, 478))


def _measurements(view, row):
    option = row.get("option", {})
    if (row.get("status") != "ok" or row.get("source") not in ("detector","detector_window")
            or option.get("sparse")):
        return None
    # Iris weights are always zero. Distinguish appearance-only from an
    # explicit exclusion, including edits saved before region reports existed.
    excluded = {str(i) for i in option.get("exclude", ())}
    edited = {str(i) for i in option.get("corrections", {})}
    iris = row.get("regions", {}).get("iris", {})
    if (excluded & {"all", "eyes", "left_eye", "right_eye", "iris"}
            or (excluded | edited).intersection(map(str, _POINTS))
            or iris.get("manual")
            or any(reason != "appearance_only" for reason in iris.get("excluded", {}).values())):
        return None
    weights = np.asarray(row["weights"], float)
    if (weights.shape != (478,) or not np.all((weights[_ANCHORS] > 0) & (weights[_ANCHORS] <= 1))
            or not set(_ANCHORS).issubset(view.get("used_ids", ()))
            or set(_ANCHORS).intersection(view.get("large_residual_ids", ()))):
        return None
    xy = np.asarray(row["xy"], float)
    raw = np.asarray(row.get("raw_xy"), float)
    if xy.shape != (478, 2) or raw.shape != xy.shape or not np.array_equal(raw[_POINTS], xy[_POINTS]):
        return None
    frame = np.array([row["width"], row["height"]], float)
    roi = np.asarray(row.get("transform", {}).get("roi", [0, 0, *frame]), float)
    points = xy[_POINTS]
    if (roi.shape != (4,) or not np.isfinite(roi).all() or not np.isfinite(frame).all()
            or not np.isfinite(points).all()
            or not np.all(points >= np.maximum(0., roi[:2]) - .5)
            or not np.all(points < np.minimum(frame, roi[:2] + roi[2:]) - .5)):
        return None
    return xy


def _iris_scale(xy, lid, iris, expected):
    """Apparent diameter relative to projection, or zero for weak pixel support."""
    left, right, upper, lower = xy[list(lid)]
    center = xy[iris]
    ring = xy[iris+1:iris+5] - center
    axes = ring[:2] - ring[2:]
    sizes = np.linalg.norm(axes, axis=1)
    width = np.linalg.norm(right - left)
    if (width < 22. or sizes.min() < max(10., .55 * expected) or sizes.max() > 1.35 * expected
            or np.linalg.norm(ring[:2] + ring[2:], axis=1).max() > .2 * sizes.min()
            or abs(axes[0] @ axes[1]) > .45 * sizes.prod()):
        return 0.
    across = (right - left) / width
    down = np.array([-across[1], across[0]])
    fraction = (center - left) @ across / width
    if (not .14 < fraction < .86 or (lower - upper) @ down < .32 * expected
            or min((center - upper) @ down, (lower - center) @ down) < .06 * expected):
        return 0.
    return sizes.max() / expected


def _estimate(head, beta, view, xy):
    K, R = np.asarray(view["K"], float), np.asarray(view["R"], float)
    t = np.asarray(view["t"], float).ravel()
    centers, radius = head.eye_centers(beta), head.eye_radius
    project(centers, K, R, t)  # validate the same pinhole convention as the renderer
    camera = -R.T @ t
    if (camera[2] < np.cos(np.deg2rad(38.)) * np.linalg.norm(camera)
            or abs(float(view.get("yaw", 0.))) > 38.):
        return None
    c = centers @ R.T + t
    if np.any(c[:, 2] <= radius):
        return None
    # 1.21 cm is the outer diameter of the Blender iris. Allow foreshortening.
    size = 1.21 * np.mean([K[0, 0], K[1, 1]]) / (c[:, 2] - radius)
    scales = [_iris_scale(xy, lid, iris, d) for lid, iris, d in zip(_LIDS, _IRIS, size)]
    if min(scales) <= 0. or min(scales) < .75 * max(scales):
        return None

    # Take the front ray/sphere intersection. Work relative to each eye
    # center to avoid subtracting two large squared camera distances.
    rays = np.column_stack([xy[list(_IRIS)], np.ones(2)]) @ np.linalg.inv(K).T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    offset = rays * (c * rays).sum(axis=1, keepdims=True) - c
    chord = radius**2 - (offset**2).sum(axis=1, keepdims=True)
    if np.any(chord <= 0.):
        return None
    axes = (offset - np.sqrt(chord) * rays) @ R / radius
    if (np.any(axes[:, 2] < np.cos(np.deg2rad(28.)))
            or axes[0] @ axes[1] < np.cos(np.deg2rad(10.))):
        return None
    # Preserve plausible convergence. Small fit errors can otherwise make
    # the two irises diverge or point to different heights in the same view.
    if axes[0, 0] < axes[1, 0] or abs(axes[0, 1] - axes[1, 1]) > .035:
        axes[:] = axes.mean(axis=0)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)

    # Both final pupil centers must clear the fitted lids, even when the
    # detector sees an open eye. Do not change expression to expose them.
    skin = head.deform(beta, view["expression"])
    tri = np.vstack([head.F[:, [0, 1, 2]], head.F[:, [0, 2, 3]]])

    def screen(v):
        return np.column_stack([project(v, K, R, t), v @ R[2] + t[2]])

    if not clear_rays(screen(skin), tri, screen(centers + radius * axes), tolerance=0.).all():
        return None
    return axes.tolist()


def estimate(head, beta, view, row):
    """Return two unit vectors in model space, or None for neutral (+Z).

    Ring consistency and pixel support cannot detect all blur or external occlusion.
    """
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            xy = _measurements(view, row)
            return None if xy is None else _estimate(head, beta, view, xy)
    except (AttributeError, KeyError, TypeError, ValueError, FloatingPointError, np.linalg.LinAlgError):
        # A missing or malformed optional observation must not block a review.
        return None
