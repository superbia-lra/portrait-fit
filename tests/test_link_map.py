"""Synthetic displacements on the untextured head, with no images on disk."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from portrait_fit import link_map, raster
from portrait_fit.camera import intrinsics, project
from portrait_fit.head import load_head


HEAD = load_head()
BETA = np.linspace(-.08, .08, len(HEAD.dV))
CROP = (42.75, 216.5, 802.25)
SIZE = 183


def camera(yaw=0.):
    c, s = np.cos(yaw), np.sin(yaw)
    return dict(K=intrinsics(900, 1200, 1910, [424.5, 603.5]),
                R=np.array([[c, 0., s], [0., -1., 0.], [s, 0., -c]]),
                t=[.25, -.5, 73.], expression=[.08, .22, .05, -.08, .09])


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


def brow_mesh(z=9., shaded=True):
    v = np.array([[-5.4, 1.5, z], [-1.2, 1.5, z], [-1.2, 2.4, z], [-5.4, 2.4, z]])
    f = np.array([[0, 1, 2], [0, 2, 3]])
    brows = dict(V=np.vstack([v, v + [6.6, 0., 0.]]), F=np.vstack([f, f + 4]))
    if shaded:
        brows["shade"] = np.array([.23, .41, .68, .78, .92, .65, .33, .28])
    return brows


@pytest.mark.parametrize("shaded", [False, True])
def test_gaze_and_brows_share_exact_snapshot_pixels_and_depth(monkeypatch, shaded):
    view = camera(.12)
    gaze = [[.28, 0., .96], [0., -.28, .96]]
    brows = brow_mesh(shaded=shaded)
    delta = np.zeros_like(HEAD.V)
    delta[:, 2] = .095
    model = replace(HEAD, V=HEAD.V + delta)
    light = raster._light
    passes = []

    def observe(depth, normals, group, *args, **kwargs):
        image = light(depth, normals, group, *args, **kwargs)
        passes.append((depth.copy(), group.copy(), image.copy()))
        return image

    monkeypatch.setattr(raster, "_light", observe)
    gray = decode(raster.render(model, BETA, view, CROP, SIZE, gaze=gaze, brows=brows))
    mapped = decode(link_map.render_map(HEAD, BETA, dict(view, gaze=gaze, brows=brows),
                                       CROP, SIZE, delta))
    # Before skin colours and antialiasing, even the occlusion boundary agrees.
    for reference, actual in zip(*passes, strict=True):
        np.testing.assert_array_equal(reference, actual)
    np.testing.assert_array_equal(mapped[:, :, 3], gray[:, :, 3])
    default = decode(link_map.render_map(HEAD, BETA, view, CROP, SIZE, delta))
    for material in (1, 2, 3):
        coverage = (passes[0][1] == material).astype(np.float32)
        inside = cv2.resize(coverage, (SIZE, SIZE), interpolation=cv2.INTER_AREA) > .99999
        assert inside.sum() > 5
        np.testing.assert_array_equal(mapped[inside], gray[inside])
        assert np.any(mapped[inside] != default[inside])


def test_brow_guide_behind_the_visible_skin_does_not_show_through():
    view = camera()
    delta = np.zeros_like(HEAD.V)
    baseline = link_map.render_map(HEAD, BETA, view, CROP, SIZE, delta)
    for brows in (None, brow_mesh(z=-3.)):
        assert link_map.render_map(HEAD, BETA, dict(view, gaze=None, brows=brows),
                                   CROP, SIZE, delta) == baseline


@pytest.mark.parametrize("failure", ["axis", "gaze", "vertex", "index", "shade", "length"])
def test_invalid_snapshot_accessories_are_rejected(failure):
    view = camera()
    view["brows"] = brow_mesh()
    if failure == "axis":
        view["gaze"] = [[0., 0., .5], [0., 0., 1.]]
    elif failure == "gaze":
        view["gaze"] = [[0., np.nan, 1.]]
    elif failure == "vertex":
        view["brows"]["V"][0, 0] = np.inf
    elif failure == "index":
        view["brows"]["F"][0, 0] = -1
    elif failure == "shade":
        view["brows"]["shade"][0] = .1
    else:
        view["brows"]["shade"] = [.5]
    with pytest.raises(ValueError):
        link_map.render_map(HEAD, BETA, view, CROP, SIZE, np.zeros_like(HEAD.V))


def test_new_surface_matches_review_crop_eyes_and_rollback(monkeypatch):
    # Treat an existing displacement as part of the parent portrait.
    base = replace(HEAD, V=HEAD.V + .12 * HEAD.dE[1])
    original = base.V.copy()
    view = camera(.24)
    zeros = np.zeros_like(base.V)
    before = link_map.render_map(base, BETA, view, CROP, SIZE, zeros)
    neutral = decode(before)
    assert neutral.shape == (SIZE, SIZE, 4)
    assert neutral[0, 0, 3] == 0 and neutral[SIZE // 2, SIZE // 2, 3] == 255
    assert np.std(neutral[neutral[:, :, 3] == 255, 1]) > 7.
    np.testing.assert_array_equal(neutral[:, :, 1], neutral[:, :, 2])

    delta = np.zeros_like(base.V)
    delta[:, 0] = .1
    changed = replace(base, V=base.V + delta)
    gray = decode(raster.render(changed, BETA, view, CROP, SIZE))
    rasterize = raster.rasterize
    eyes = []

    def observe(*args, **kwargs):
        result = rasterize(*args, **kwargs)
        eyes.append(np.isin(result[2], [1, 3]).astype(np.float32))
        return result

    monkeypatch.setattr(raster, "rasterize", observe)
    colored = decode(link_map.render_map(base, BETA, view, CROP, SIZE, delta))
    assert np.any(neutral[:, :, 3] != gray[:, :, 3])
    np.testing.assert_array_equal(colored[:, :, 3], gray[:, :, 3])
    inside = cv2.resize(eyes[0], (SIZE, SIZE), interpolation=cv2.INTER_AREA) > .99999
    assert inside.sum() > 5
    np.testing.assert_array_equal(colored[inside], gray[inside])
    assert before == link_map.render_map(base, BETA, view, CROP, SIZE, zeros)
    np.testing.assert_array_equal(base.V, original)
    np.testing.assert_array_equal(delta[:, 0], .1)


def test_displacement_is_measured_after_subdivision_in_three_dimensions():
    delta = np.zeros_like(HEAD.V)
    a, b = HEAD.F[0, :2]
    delta[a] = [.03, .04, .12]
    delta[b] = -delta[a]
    *_, material, mm = link_map._surface(HEAD, BETA, camera()["expression"], delta)
    smooth, _ = raster.subdivide(delta, HEAD.F)
    expected = np.linalg.norm(smooth, axis=1) * 10.
    np.testing.assert_allclose(mm[material == 0], expected, atol=2.e-12, rtol=0.)
    assert not mm[material != 0].any()
    scalar, _ = raster.subdivide(np.linalg.norm(delta, axis=1)[:, None], HEAD.F)
    assert np.max(np.abs(expected - scalar[:, 0] * 10.)) > .1


@pytest.mark.parametrize("mm, rgb", [
    (.5, [119, 190, 196]), (1., [19, 135, 147]), (1.5, [237, 164, 75]), (2., [187, 69, 44]),
])
def test_depth_only_motion_uses_fixed_model_millimetres(mm, rgb):
    view = camera()
    delta = np.zeros_like(HEAD.V)
    delta[:, 2] = mm / 10.
    gray = decode(raster.render(replace(HEAD, V=HEAD.V + delta), BETA, view, CROP, SIZE))
    paint = decode(link_map.render_map(HEAD, BETA, view, CROP, SIZE, delta))
    mid = SIZE // 2
    assert paint[mid, mid, 3] == 255
    shade = .5 + .5 * gray[mid, mid, 1] / 231.
    np.testing.assert_allclose(paint[mid, mid, 2::-1], np.asarray(rgb) * shade, atol=2.)


def test_local_patch_follows_the_camera_and_hidden_back_is_not_painted():
    view = camera(-.18)
    center = HEAD.L[HEAD.ids == 116][0]
    delta = np.zeros_like(HEAD.V)
    delta[np.linalg.norm(HEAD.V - center, axis=1) < 1.7, 2] = .1
    paint = decode(link_map.render_map(HEAD, BETA, view, CROP, SIZE, delta))
    anchor = HEAD.anchors(HEAD.deform(BETA, view["expression"]) + delta)[HEAD.ids == 116]
    uv = raster.in_crop(project(anchor, view["K"], view["R"], view["t"]), CROP, SIZE)[0]
    y, x = np.nonzero(paint[:, :, 1].astype(float) - paint[:, :, 2] > 50.)
    assert len(x) > 20
    assert np.linalg.norm(uv - [x.mean(), y.mean()]) < 5.

    back = np.zeros_like(HEAD.V)
    back[(HEAD.V[:, 2] < -9.) & (abs(HEAD.V[:, 0]) < 1.5), 2] = .1
    assert back.any()
    untouched = link_map.render_map(HEAD, BETA, camera(), CROP, SIZE, np.zeros_like(back))
    assert link_map.render_map(HEAD, BETA, camera(), CROP, SIZE, back) == untouched


@pytest.mark.parametrize("failure", [
    "nan", "inf", "magnitude", "width", "text", "bool", "size", "fractional_size",
    "crop", "frame", "beta", "expression", "camera", "translation", "rotation", "behind",
    "vertices", "face", "eye",
])
def test_malformed_geometry_and_frame_are_rejected(failure):
    view = camera()
    delta = np.zeros_like(HEAD.V)
    args = dict(head=HEAD, beta=BETA.copy(), camera=view, crop=CROP, size=SIZE, delta=delta)
    if failure == "nan":
        delta[2, 0] = np.nan
    elif failure == "inf":
        delta[0, 2] = np.inf
    elif failure == "magnitude":
        delta[0] = [.15, .15, 0.]
    elif failure == "width":
        args["delta"] = delta[:, :2]
    elif failure == "text":
        args["delta"] = delta.astype(str)
    elif failure == "bool":
        args["delta"] = delta.astype(bool)
    elif failure == "size":
        args["size"] = 1281
    elif failure == "fractional_size":
        args["size"] = 120.5
    elif failure == "crop":
        args["crop"] = (100., 0., 0.)
    elif failure == "frame":
        args["crop"] = (15000., 12000., 100.)
    elif failure == "beta":
        args["beta"][0] = np.nan
    elif failure == "expression":
        view["expression"] = [0.]
    elif failure == "camera":
        del view["K"]
    elif failure == "translation":
        view["t"] = [[[0., 0., 73.]]]
    elif failure == "rotation":
        view["R"][0, 0] = -1.
    elif failure == "behind":
        view["t"] = [0., 0., -73.]
    elif failure == "vertices":
        vertices = HEAD.V.copy()
        vertices[0, 0] = np.inf
        args["head"] = replace(HEAD, V=vertices)
    elif failure == "face":
        faces = HEAD.F.copy()
        faces[0, 0] = len(HEAD.V)
        args["head"] = replace(HEAD, F=faces)
    else:
        args["head"] = replace(HEAD, eye_radius=-1.)
    with pytest.raises(ValueError):
        link_map.render_map(**args)
