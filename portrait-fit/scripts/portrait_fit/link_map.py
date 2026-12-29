"""Fixed-scale displacement on the visible surface of a static comparison."""
from dataclasses import replace

import cv2
import numpy as np

from . import raster
from .camera import project
from .linkage import MAX_CM


_MM = (0., .5, 1., 1.5, 2.)
_RGB = np.array([[231, 231, 231], [119, 190, 196], [19, 135, 147],
                 [237, 164, 75], [187, 69, 44]], dtype=np.float32)


def _numeric(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Invalid displacement map input")
    return a.astype(float, copy=False)


def _palette(mm):
    """sRGB anchors in model millimetres, independent of this image's peak."""
    return np.column_stack([np.interp(mm, _MM, channel) for channel in _RGB.T])


def _surface(head, beta, expression, delta):
    v = _numeric(head.V, (len(head.V), 3))
    f = np.asarray(head.F)
    if (f.ndim != 2 or f.shape[1] != 4 or f.dtype.kind not in "iu" or not f.size
            or f.min() < 0 or f.max() >= len(v) or len(np.unique(f)) != len(v)
            or np.any(np.diff(np.sort(f, axis=1), axis=1) == 0)
            or _numeric(head.eye_radius, ()) <= 0.):
        raise ValueError("Invalid displacement map geometry")
    delta = _numeric(delta, v.shape)
    if np.any(np.abs(delta) > MAX_CM) or np.any(np.linalg.norm(delta, axis=1) > MAX_CM):
        raise ValueError("Displacement exceeds the model limit")

    # Smooth vectors before measuring their lengths. Opposing changes on
    # neighbouring cage points can cancel on the actual preview surface.
    previous, _ = raster.subdivide(head.deform(beta, expression), f)
    current = replace(head, V=v + delta)
    verts, normals, faces, materials = raster._geometry(current, beta, expression)
    mm = np.zeros(len(verts), dtype=float)
    mm[:len(previous)] = 10. * np.linalg.norm(verts[:len(previous)] - previous, axis=1)
    # The appended eyeballs stay fixed and participate in the same depth test.
    return verts, normals, faces, materials, mm


def _with_brows(surface, brows):
    """Append the posed triangles to the same depth pass as the skin and eyes."""
    verts, normals, faces, materials, mm = surface
    v, f = np.asarray(brows["V"]), np.asarray(brows["F"])
    if (v.ndim != 2 or v.shape[1] != 3 or v.dtype.kind not in "iuf" or not np.isfinite(v).all()
            or f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iu" or not f.size
            or f.min() < 0 or f.max() >= len(v)):
        raise ValueError("Invalid displacement map brows")
    ns = np.zeros_like(v)
    nf = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for j in range(3):
        np.add.at(ns, f[:, j], nf)
    # Each triangle uses a single material, so the perspective-correct scalar
    # carries skin millimetres or the brow multiplier, never a mix of the two.
    multiplier = np.ones(len(v))
    if "shade" in brows:
        shade = _numeric(brows["shade"], (len(v),))
        if shade.min() < .20 or shade.max() > 1.:
            raise ValueError("Invalid brow shading")
        multiplier = shade / .34
    return (np.vstack([verts, v]), np.vstack([normals, raster._normalize(ns)]),
            np.vstack([faces, f.astype(np.intp) + len(verts)]),
            np.r_[materials, np.full(len(v), 2, np.uint8)], np.r_[mm, multiplier])


def render_map(head, beta, camera, crop, size, delta):
    """Return a transparent PNG aligned with raster.render at the new surface.

    The head already carries neutral identity edits and the old per-view actions.
    Optional camera gaze and posed brows share the snapshot's lighting and depth.
    Only the supplied displacement field (in model cm) colours the skin.
    """
    if not isinstance(size, (int, np.integer)) or not 32 <= size <= 1280:
        raise ValueError("Invalid displacement map size")
    size = int(size)
    sample = min(1280, round(size * 1.6))
    try:
        crop = _numeric(crop, (3,))
        if crop[2] <= 0.:
            raise ValueError("Invalid displacement map crop")
        beta = _numeric(beta, (len(head.dV),))
        expression = _numeric(camera["expression"], (len(head.dE),))
        R = _numeric(camera["R"], (3, 3))
        t = np.asarray(camera["t"])
        if t.shape not in ((3,), (1, 3), (3, 1)):
            raise ValueError("Invalid camera translation")
        t = _numeric(t.ravel(), (3,))
        gaze, brows = camera.get("gaze"), camera.get("brows")
        if gaze is not None:
            gaze = _numeric(gaze, (2, 3))
            if not np.allclose(np.linalg.norm(gaze, axis=1), 1., rtol=0., atol=1.e-6):
                raise ValueError("Expected two unit gaze axes in model space")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            K = raster.crop_camera(_numeric(camera["K"], (3, 3)), crop, sample)
            surface = _surface(head, beta, expression, delta)
            if brows is not None:
                surface = _with_brows(surface, brows)
            verts, normals, faces, materials, scalar = surface
            screen = np.column_stack([project(verts, K, R, t), verts @ R[2] + t[2]])
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError, FloatingPointError) as exc:
        raise ValueError("Invalid displacement map input") from exc

    depth, light, group, magnitude = raster.rasterize(
        screen, faces, normals @ R.T, materials, sample, tone=scalar)
    if not np.any(depth):
        raise ValueError("The head is outside the displacement map frame")
    gray = np.where(group == 2, magnitude, 1.) if brows is not None and "shade" in brows else None
    image = raster._light(depth, light, group, R, gaze, gray)
    skin = (depth > 0.) & (group == 0)
    # Green is 231 at full light in the neutral shader. Keep half its shading
    # for relief while retaining a fixed colour scale even in deep creases.
    shade = .5 + .5 * image[skin, 1].astype(float) / 231.
    rgb = _palette(magnitude[skin]) * shade[:, None]
    image[skin, :3] = np.rint(rgb[:, ::-1]).astype(np.uint8)

    # Match the review renderer's antialiasing and straight-alpha PNG output.
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    edge = (image[:, :, 3] > 0) & (image[:, :, 3] < 255)
    image[edge, :3] = np.clip(image[edge, :3].astype(float) * 255. / image[edge, 3:4],
                              0, 255).astype(np.uint8)
    ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 4])
    if not ok:
        raise ValueError("Could not encode displacement map")
    return png.tobytes()
