"""Appearance-only gaze, independent of pose, shape and visibility fitting."""
from copy import deepcopy

import cv2
import numpy as np
import pytest

from portrait_fit.camera import intrinsics, project
from portrait_fit.head import load_head
from portrait_fit.raster import in_crop, render


H = load_head()


def example(axes=((.145, .045, 1.), (.086, .045, 1.)), rotation=(5., -13., 10.), focal=1700.):
    beta = np.zeros(len(H.dV))
    beta[H.shape_names.index("eye_spacing")] = .4
    K = intrinsics(900, 880, focal, (451., 437.))
    R = np.diag([1., -1., -1.]) @ cv2.Rodrigues(np.deg2rad(rotation))[0]
    t = np.array([.6, -.4, 74.])
    view = dict(K=K, R=R, t=t, expression=np.zeros(len(H.dE)), used_ids=H.ids.tolist())
    xy = np.zeros((478, 2))
    xy[H.ids] = project(H.anchors(H.deform(beta)), K, R, t)
    directions = np.asarray(axes) / np.linalg.norm(axes, axis=1, keepdims=True)
    centers = H.eye_centers(beta)
    xy[[468, 473]] = project(centers + H.eye_radius * directions, K, R, t)
    for i, center, axis in zip((468, 473), centers, directions):
        u = np.cross([0., 1., 0.], axis)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        rim = center + np.sqrt(H.eye_radius**2 - .605**2) * axis
        xy[i+1:i+5] = project(rim + .605 * np.array([u, v, -u, -v]), K, R, t)
    weights = np.zeros(478)
    weights[H.ids] = 1.
    row = dict(status="ok", source="detector", xy=xy, raw_xy=xy.copy(), weights=weights,
               width=900, height=880, transform=dict(roi=[0, 0, 900, 880]),
               option=dict(exclude=[], corrections={}))
    return beta, view, row, directions


def test_recovers_converging_rays_in_head_order_without_changing_observations_or_model():
    from portrait_fit.gaze import estimate
    beta, view, row, truth = example()
    frozen = deepcopy((beta, view, row, H.V, H.eyes))
    result = estimate(H, beta, view, row)
    assert isinstance(result, list)
    np.testing.assert_allclose(result, truth, atol=1.e-9)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1., atol=1.e-9)
    for before, after in zip(frozen, (beta, view, row, H.V, H.eyes)):
        np.testing.assert_equal(before, after)


@pytest.mark.parametrize("missing", [("source",), ("status",), ("raw_xy",), ("used_ids",),
                                     ("source", "status", "raw_xy", "used_ids")])
def test_missing_detector_or_fit_provenance_forces_neutral(missing):
    from portrait_fit.gaze import estimate
    beta, view, row, _ = example()
    for field in missing:
        del (view if field == "used_ids" else row)[field]
    assert estimate(H, beta, view, row) is None


def test_window_detection_already_uses_full_frame_pixels_and_same_quality_limits():
    from portrait_fit.gaze import estimate
    beta, view, row, truth = example()
    row.update(source="detector_window", transform=dict(roi=[180, 130, 480, 480]))
    np.testing.assert_allclose(estimate(H, beta, view, row), truth, atol=1.e-9)
    row["transform"]["roi"][2] = 200
    assert estimate(H, beta, view, row) is None
    beta, view, row, _ = example(focal=170.)
    row["source"] = "detector_window"
    assert estimate(H, beta, view, row) is None


@pytest.mark.parametrize("issue", ["sparse", "manual", "excluded", "excluded_iris", "hidden",
                                   "blink", "damaged_ring", "nonfinite", "off_roi", "shifted",
                                   "iris_edit", "bad_roi", "bad_mask", "size_disagreement"])
def test_bad_evidence_in_one_eye_disables_both(issue):
    from portrait_fit.gaze import estimate
    beta, view, row, _ = example()
    if issue == "sparse":
        row.update(source="manual_sparse", raw_xy=[])
    elif issue == "manual":
        row["option"]["corrections"]["473"] = row["xy"][473].tolist()
    elif issue == "excluded":
        row["weights"][145] = 0.
    elif issue == "excluded_iris":
        row["regions"] = {"iris": {"excluded": {"469": "manual_exclusion"}}}
    elif issue == "hidden":
        view["used_ids"].remove(159)
    elif issue == "blink":
        row["xy"][386] = row["xy"][374]
    elif issue == "damaged_ring":
        row["xy"][474] = row["xy"][473]
    elif issue == "nonfinite":
        row["xy"][468, 0] = np.nan
    elif issue == "off_roi":
        row["transform"]["roi"][2] = 420
    elif issue == "shifted":
        row["xy"][468:473] += [2., 0.]
    elif issue == "iris_edit":
        row["regions"] = {"iris": {"manual": [477]}}
    elif issue == "bad_roi":
        row["transform"] = None
    elif issue == "bad_mask":
        row["weights"][386] = np.inf
    elif issue == "size_disagreement":
        row["xy"][474:478] = row["xy"][473] + .65 * (row["xy"][474:478] - row["xy"][473])
    if issue != "shifted" and issue != "sparse":
        row["raw_xy"] = row["xy"].copy()
    assert estimate(H, beta, view, row) is None


@pytest.mark.parametrize("case", [dict(focal=170.), dict(rotation=(2., 58., 0.)),
                                  dict(rotation=(50., 0., 0.)),
                                  dict(axes=((.2, 0., 1.), (-.2, 0., 1.))),
                                  dict(axes=((.7, 0., 1.), (.7, 0., 1.)))])
def test_rejects_underresolved_oblique_or_inconsistent_eyes(case):
    from portrait_fit.gaze import estimate
    beta, view, row, _ = example(**case)
    assert estimate(H, beta, view, row) is None


def test_mild_divergence_is_replaced_by_a_common_axis():
    from portrait_fit.gaze import estimate
    beta, view, row, truth = example(axes=((.06, .07, 1.), (.12, .04, 1.)))
    mid = truth.mean(axis=0)
    np.testing.assert_allclose(estimate(H, beta, view, row), [mid/np.linalg.norm(mid)]*2, atol=1.e-9)


def test_estimate_requires_unobstructed_fitted_eyes():
    from dataclasses import replace
    from portrait_fit.gaze import estimate
    beta, view, row, _ = example(rotation=(0., 0., 0.))
    # Simulate a misplaced lid surface in front of one eye.
    patch = np.array([[-4., -1., 9.], [-2., -1., 9.], [-2., 1., 9.], [-4., 1., 9.]])
    blocked = replace(H, V=np.vstack([H.V, patch]),
                      F=np.vstack([H.F, len(H.V) + np.arange(4)]),
                      dV=np.pad(H.dV, ((0, 0), (0, 4), (0, 0))),
                      dE=np.pad(H.dE, ((0, 0), (0, 4), (0, 0))))
    assert estimate(H, beta, view, row) is not None
    assert estimate(blocked, beta, view, row) is None


@pytest.mark.parametrize("bad", [[[0., 0., 1.]], [[0., 0., 0.]]*2, [[np.nan, 0., 1.]]*2])
def test_render_rejects_invalid_axes(bad):
    beta, view, _, _ = example()
    with pytest.raises(ValueError, match="gaze"):
        render(H, beta, view, [0., 0., 900.], 80, gaze=bad)


def test_render_moves_pupils_to_projected_centers_preserving_face_silhouette_and_neutral():
    beta, view, _, truth = example(axes=((.17, 0., 1.), (-.08, 0., 1.)), rotation=(0., 0., 0.))
    crop = [110., 100., 660.]
    neutral = render(H, beta, view, crop, 640)
    assert neutral == render(H, beta, view, crop, 640, gaze=[[0., 0., 1.]] * 2)
    posed = render(H, beta, view, crop, 640, gaze=truth.tolist())
    a, b = [cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
            for buf in (neutral, posed)]
    np.testing.assert_array_equal(a[:, :, 3], b[:, :, 3])
    pixels = project(H.eye_centers(beta) + H.eye_radius * truth, view["K"], view["R"], view["t"])
    y, x = np.indices(a.shape[:2])
    eye_mask = np.zeros_like(x, bool)
    for u, v in in_crop(pixels, crop, 640):
        distance = np.hypot(x-u, y-v)
        dark = (distance < 8.) & (b[:, :, 1] < 32)
        assert dark.sum() > 55
        np.testing.assert_allclose([x[dark].mean(), y[dark].mean()], [u, v], atol=.65)
        eye_mask |= distance < 28.
    np.testing.assert_array_equal(a[~eye_mask], b[~eye_mask])
    assert np.count_nonzero(a != b) > 500
