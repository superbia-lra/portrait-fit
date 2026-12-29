"""Perspective cameras in pixel-center coordinates, x right and y down.

Head axes are right/up/toward the viewer. The world-to-camera mapping is
R @ point + t, with positive depth in front. A frontal view uses diag(1,-1,-1).
"""

import cv2
import numpy as np


def _array(value, shape, name):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite and have shape {shape}")
    return a


def _points(value, dims, name):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != dims or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite N x {dims} array")
    return np.ascontiguousarray(a)


def _calibration(K):
    K = _array(K, (3, 3), "K")
    if (K[0, 0] <= 0 or K[1, 1] <= 0 or K[0, 1] != 0 or K[1, 0] != 0
            or not np.array_equal(K[2], [0, 0, 1])):
        raise ValueError("K must describe a zero-skew pinhole with positive focal lengths")
    return np.ascontiguousarray(K)


def intrinsics(width, height, f, principal=None):
    """Build a square-pixel K. Focal length and optional (cx, cy) are in pixels."""
    w, h, f = _array([width, height, f], (3,), "width, height and focal length")
    if min(w, h, f) <= 0 or not w.is_integer() or not h.is_integer():
        raise ValueError("Image dimensions must be positive integers and f must be positive")
    if principal is None:
        principal = ((w - 1) / 2, (h - 1) / 2)
    cx, cy = _array(principal, (2,), "principal")
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])


def project(points, K, R, t):
    """Project N x 3 points to N x 2 image coordinates without lens distortion."""
    points = _points(points, 3, "points")
    K = _calibration(K)
    R = _array(R, (3, 3), "R")
    t = _array(np.ravel(t), (3,), "t")
    if not np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-6) or np.linalg.det(R) < 0:
        raise ValueError("R must be a proper rotation")
    camera = points @ R.T + t
    if np.any(camera[:, 2] <= 0):
        raise ValueError("All points must be in front of the camera")
    pixels = camera @ K.T
    return pixels[:, :2] / pixels[:, 2:]


def initial_pose(points, xy, K):
    """Estimate (3 x 3 R, length-3 t) from at least four matched landmarks."""
    points = _points(points, 3, "points")
    xy = _points(xy, 2, "xy")
    K = _calibration(K)
    if len(points) != len(xy) or len(points) < 4:
        raise ValueError("Pose needs at least four matching landmark pairs")
    for data in (points, xy):
        if len(np.unique(data, axis=0)) < 4 or np.linalg.matrix_rank(data - data.mean(0)) < 2:
            raise ValueError("Pose needs four distinct landmarks that are not collinear")

    # Normalize object units for PnP, then restore the original origin and scale.
    center = points.mean(0)
    scale = np.max(np.abs(points - center))
    normalized = (points - center) / scale
    best, best_error = None, np.inf
    methods = [cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP]
    if len(points) == 4:
        # AP3P enumerates alternate poses when the other seeds both refine
        # to the same wrong local minimum. Score every solution on all points.
        methods.append(cv2.SOLVEPNP_AP3P)
    for method in methods:
        try:
            _, rotations, translations, _ = cv2.solvePnPGeneric(
                normalized, xy, K, None, flags=method
            )
        except cv2.error:
            continue
        for rotation, translation in zip(rotations, translations):
            if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
                continue
            try:
                rotation, translation = cv2.solvePnPRefineLM(
                    normalized, xy, K, None, rotation, translation
                )
                R = cv2.Rodrigues(rotation)[0]
                t = translation.ravel() * scale - R @ center
                error = np.linalg.norm(project(points, K, R, t) - xy)
            except (cv2.error, ValueError):
                continue
            if error < best_error:
                best, best_error = (R, t), error
    if best is None:
        raise ValueError("Could not find a finite pose with all landmarks in front")
    return best
