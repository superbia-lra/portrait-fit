"""Perspective visibility and pose-dependent contour correspondences.

The tests target the skin mesh. Occlusion by hair, glasses or clothing still
requires an input exclusion, and no estimated contour becomes new evidence.
"""
from functools import lru_cache

import numpy as np

from .camera import project


def _screen(v, K, R, t):
    depth = v @ R[2] + t[2]
    return np.column_stack([project(v, K, R, t), depth])


def clear_rays(screen, triangles, query, tolerance=.032):
    """Screen arrays contain (pixel x, pixel y, camera depth in model units)."""
    if len(query) == 0:
        return np.zeros(0, bool)
    poly = screen[triangles]
    # Cull most triangles with a cheap 2-D box test before testing barycentrics.
    u, v = poly[:, :, 0], poly[:, :, 1]
    xmin, xmax, ymin, ymax = u.min(1), u.max(1), v.min(1), v.max(1)
    matches = np.ones(len(query), bool)
    for j, (x, y, z) in enumerate(query):
        possible = (xmin <= x) & (xmax >= x) & (ymin <= y) & (ymax >= y)
        a, b, c = poly[possible].transpose(1, 0, 2)
        dx, dy = x-a[:, 0], y-a[:, 1]
        px, py = b[:, 0]-a[:, 0], b[:, 1]-a[:, 1]
        qx, qy = c[:, 0]-a[:, 0], c[:, 1]-a[:, 1]
        det = px*qy-py*qx
        det[np.abs(det) < 1e-10] = np.nan
        w1, w2 = (dx*qy-dy*qx) / det, (dy*px-dx*py) / det
        w0 = 1-w1-w2
        inside = (w1 >= -1e-7) & (w2 >= -1e-7) & (w0 >= -1e-7)
        inv = w0/a[:, 2] + w1/b[:, 2] + w2/c[:, 2]
        matches[j] = not np.any(inside & ((z - tolerance)*inv > 1.))
    return matches


@lru_cache(maxsize=3)
def _topology(raw, count):
    f = np.frombuffer(raw, np.int32).reshape(-1, 4)
    tris = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    edges = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    order = np.argsort(edges[:, 0].astype(np.int64)*count + edges[:, 1], kind="stable")
    if not np.array_equal(edges[order[0::2]], edges[order[1::2]]):
        raise ValueError("Expected closed, manifold head")
    return tris, edges[order[::2]], (order % len(tris)).reshape(-1, 2)


def visible(head, V, K, R, t):
    """Return a bool per surface landmark. Recompute after pose/shape changes."""
    screen = _screen(V, K, R, t)
    tri = _topology(head.F.astype(np.int32, copy=False).tobytes(), len(V))[0]
    use = clear_rays(screen, tri, _screen(head.anchors(V), K, R, t))
    eye = -R.T @ np.asarray(t).ravel()
    # A predicted far eyelid at grazing incidence is unreliable even if barely visible.
    if abs(np.arctan2(eye[0], eye[2])) > np.deg2rad(52):
        far = head.L[:, 0] * eye[0] < 0
        use[far & np.isin(head.roles, ["lid", "corner", "brow"])] = False
    return use


def contour_contacts(head, V, K, R, t, target):
    """Nearest visible cheek/jaw edge to each corresponding observed segment.

    target is head.ids-ordered (M, 2). Non-finite rows are ignored. Returns
    arrays a,b,w,mask indexed like head.ids. Contact = V[a]*(1-w)+V[b]*w.
    Freeze the contacts during a continuous solve and refresh between passes.
    """
    screen = _screen(V, K, R, t)
    tris, edges, pairs = _topology(head.F.astype(np.int32, copy=False).tobytes(), len(V))
    p, q, r = screen[tris, :2].transpose(1, 0, 2)
    fwd = (q[:, 0]-p[:, 0])*(r[:, 1]-p[:, 1]) < (q[:, 1]-p[:, 1])*(r[:, 0]-p[:, 0])
    seam = edges[fwd[pairs[:, 0]] != fwd[pairs[:, 1]]]
    pos = V[seam].mean(axis=1)
    x, y, z = pos.T
    # Require both endpoints in the anatomical cheek/jaw band in the reference
    # topology as well. An eyelid or ear may look like a silhouette at a yaw.
    xb, yb, zb = head.V[seam].transpose(2, 0, 1)
    band = ((yb > -11.95) & (yb < 2.85) & (zb > -1.75) &
            (np.abs(xb) > np.clip(.71*(yb+10.6), .10, 4.82)) &
            ((yb < -9.05) | (zb < 8.25)) &
            (((np.abs(xb)-3.08)**2 + yb**2 + (zb-5.95)**2) > 2.13**2))
    eligible = ((y > -11.9) & (y < 2.25) & (z > -1.65) & band.all(axis=1) &
                (np.abs(x) > np.clip(.68*(y+10.75), .12, 3.95)))
    seam, pos = seam[eligible], pos[eligible]
    clear = clear_rays(screen, tris, _screen(pos, K, R, t), tolerance=.10)
    seam, pos = seam[clear], pos[clear]
    # Restrict search by anatomical band and side so an ear or neck cannot match a jaw.
    p, q = screen[seam, :2].transpose(1, 0, 2)
    d = q - p
    length2 = np.maximum(np.sum(d*d, axis=1), 1e-8)
    base = head.anchors(V)
    a, b = head.tri[:, 0].copy(), head.tri[:, 0].copy()
    weights = np.zeros(len(base))
    mask = np.zeros(len(base), dtype=bool)
    camera = -R.T @ np.asarray(t).ravel()
    yaw = np.arctan2(camera[0], camera[2])
    scale = float(K[0, 0]) / t[2]
    for j in np.flatnonzero((head.roles == "outline") & np.isfinite(target).all(axis=1)):
        # At a profile the visible upper contour can be an ear fold. Do not
        # substitute this internal edge for either side of the cheek.
        if abs(yaw) > np.deg2rad(45) and head.ids[j] in (127,356,234,454,93,323,132,361):
            continue
        if abs(yaw) > np.deg2rad(49) and camera[0]*base[j, 0] < 0:
            continue
        usable = (pos[:, 0]*base[j, 0] > 0) & (np.abs(pos[:, 1]-base[j, 1]) < 2.35)
        if not usable.any():
            continue
        frac = np.clip(np.sum(d * (target[j]-p), axis=1)/length2, 0., 1.)
        pixel = np.linalg.norm(p + frac[:, None]*d - target[j], axis=1)
        cost = pixel + .135 * scale * np.abs(pos[:, 1]-base[j, 1])
        k = np.argmin(np.where(usable, cost, np.inf))
        if pixel[k] > 2.95 * scale:
            continue
        a[j], b[j] = seam[k]
        z0, z1 = screen[a[j], 2], screen[b[j], 2]
        weights[j] = frac[k]*z0 / ((1-frac[k])*z1+frac[k]*z0)
        mask[j] = True
    if mask.any():
        points = V[a[mask]] * (1-weights[mask, None]) + V[b[mask]] * weights[mask, None]
        mask[mask] = clear_rays(screen, tris, _screen(points, K, R, t), tolerance=.10)
    return a, b, weights, mask

