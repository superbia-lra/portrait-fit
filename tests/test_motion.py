"""Synthetic, view-local tissue residuals and malformed layer counterexamples."""
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from portrait_fit import motion
from portrait_fit.detail_guard import _LIDS, _LIPS, issues
from portrait_fit.head import load_head
from test_detail import fixture


@pytest.fixture(scope="module")
def h():
    return load_head()


def photo(h, *, stretch=0., lift=0., lid=0., yaw=0., smile=0.):
    t = np.zeros_like(h.L)
    t[np.isin(h.ids, (61, 78)), 0] = -stretch
    t[np.isin(h.ids, (291, 308)), 0] = stretch
    t[np.isin(h.ids, (36, 101, 118, 50, 116, 266, 330, 347, 280, 345)), 1] = lift
    t[np.isin(h.ids, (144, 145, 153, 373, 374, 380)), 1] = lid
    rows, beta, views = fixture(h, t, (yaw,), expr=[.1, smile, .08, 0., 0.])
    return beta, views[0], rows[0]


def evaluate(h, beta, view, row):
    old = deepcopy((view, row))
    initial = h.V.copy()
    layer = motion.estimate(h, beta, view, row)
    assert (view, row) == old
    np.testing.assert_array_equal(h.V, initial)
    assert layer and layer["schema"] == "motion-1"
    assert layer["indices"] == sorted(set(layer["indices"]))
    assert all(data["after_px"] < data["before_px"] for data in layer["signals"].values())
    restored = json.loads(json.dumps(layer, allow_nan=False))
    d = motion.offset(h, dict(view, motion=restored))
    assert np.max(np.linalg.norm(d, axis=1)) <= .20
    assert not issues(h, beta, d, [view["expression"]])
    assert not motion.offset(h, view).any()
    return layer["signals"], d


@pytest.mark.parametrize("stretch, yaw", [(.17, 0.), (-.15, 24.), (.11, -25.)])
def test_commissure_width_recovers_without_changing_lip_gap(h, stretch, yaw):
    signals, d = evaluate(h, *photo(h, stretch=stretch, yaw=yaw, smile=.35))
    assert set(signals) == {"mouth"}
    a = dict(zip(h.ids, h.anchors(d)))
    for left, right in ((61, 291), (78, 308)):
        assert .4 < (a[right][0] - a[left][0]) / (2 * stretch) < 1.
    assert not d[:, 1:].any()
    assert not d[np.abs(h.V[:, 1]) < 2.].any()
    assert not a[13].any() and not a[14].any()


def test_cheek_and_lid_signals_are_local_and_reversible(h):
    beta, view, row = photo(h, stretch=.12, lift=.15, lid=.08, yaw=-19., smile=.47)
    signals, d = evaluate(h, beta, view, row)
    assert set(signals) == {"mouth", "cheeks", "lower_lids"}
    a = dict(zip(h.ids, h.anchors(d)))
    for cheek, lower in ((118, 145), (347, 374)):
        assert .02 < a[lower][1] < a[cheek][1] < .15
    for (upper, lower), center in zip(_LIDS, h.eye_centers(beta)):
        assert not d[upper].any()
        radius = h.deform(beta, view["expression"])[lower] - center
        np.testing.assert_allclose(np.linalg.norm(radius + d[lower], axis=1),
                                   np.linalg.norm(radius, axis=1), atol=.001)
    assert not d[h.V[:, 2] < 3.].any()
    assert not h.anchors(d)[np.isin(h.roles, ("chin", "corner", "bridge"))].any()


def test_unconfirmed_lower_lid_stays_put_without_losing_cheek_evidence(h):
    beta, view, row = photo(h, lift=.15, lid=.08)
    row["weights"][374] = 0.
    signals, d = evaluate(h, beta, view, row)
    assert set(signals) == {"cheeks"}
    for upper, lower in _LIDS:
        assert not d[upper + lower].any()
    assert not d[_LIPS[0] + _LIPS[1]].any()


def test_mimic_is_already_composed_and_never_applied_twice(h):
    shaped = replace(h, V=h.V + .15 * h.dE[1])
    beta, view, row = photo(shaped, smile=.5)
    view["pose"] = {"schema": "ignored"}
    assert motion.estimate(shaped, beta, view, row) is None
    assert not motion.offset(shaped, dict(view, motion=None)).any()


@pytest.mark.parametrize("failure", (
    "masked", "far", "manual", "only_one_side", "large", "outlier", "wrong_sign",
    "low_weight", "low_resolution", "invalid_camera", "off_frame", "failed", "nonfinite"))
def test_inconsistent_or_hidden_commissures_cannot_drive_a_smile(h, failure):
    beta, view, row = photo(h, stretch=.13, yaw=48. if failure == "far" else 2.)
    if failure == "masked":
        view["used_ids"].remove(308)
    if failure == "manual":
        row["source"] = "manual_sparse"
    if failure == "only_one_side":
        clean = photo(h, yaw=2.)[2]
        for k in (61, 78):
            row["xy"][k] = clean["xy"][k]
    if failure == "large":
        view["large_residual_ids"] = [78]
    if failure == "outlier":
        row["xy"][13][0] += 300
    if failure == "wrong_sign":
        row["xy"][308][0] -= 8.
    if failure == "low_weight":
        row["weights"][61] = .01
    if failure == "low_resolution":
        view["K"][0][0] = view["K"][1][1] = 300.
    if failure == "invalid_camera":
        view["R"][0][0] = 0.
    if failure == "off_frame":
        row["width"] = 540
    if failure == "failed":
        row["status"] = "skipped"
    if failure == "nonfinite":
        row["xy"][61][1] = np.nan
    assert motion.estimate(h, beta, view, row) is None


def test_squint_and_one_high_cheek_do_not_imply_a_smile(h):
    beta, view, row = photo(h, lid=.10, smile=.42)
    assert motion.estimate(h, beta, view, row) is None
    for k in (36, 101, 118, 50, 116):
        row["xy"][k][1] -= 5.
    assert motion.estimate(h, beta, view, row) is None


def test_subpixel_noise_on_static_half_cannot_validate_a_unilateral_stretch(h):
    beta, view, row = photo(h, stretch=.15, yaw=-18.)
    clean = photo(h, yaw=-18.)[2]
    for k in (61, 78):
        row["xy"][k] = [clean["xy"][k][0] - .18, clean["xy"][k][1]]
    assert motion.estimate(h, beta, view, row) is None


def test_two_cheek_samples_require_corresponding_lower_lid_motion(h):
    beta, view, row = photo(h, smile=.48)
    for k in (36, 118, 266, 347):
        row["xy"][k][1] -= 4.
    for k in (116, 345):
        row["weights"][k] = 0.
    assert motion.estimate(h, beta, view, row) is None


def test_camera_similarity_and_already_fitted_smile_are_not_motion(h):
    beta, view, row = photo(h, yaw=-16., smile=.67)
    assert motion.estimate(h, beta, view, row) is None
    xy = np.asarray(row["xy"]) - 500.
    row["xy"] = (xy @ [[1.052, .019], [-.019, 1.052]] + [504., 497.]).tolist()
    assert motion.estimate(h, beta, view, row) is None


def test_guard_is_required_for_every_step(h, monkeypatch):
    monkeypatch.setattr(motion, "safe_step", lambda *a: False)
    assert motion.estimate(h, *photo(h, stretch=.15, lift=.11, lid=.08)) is None


def test_bad_layer_never_changes_the_neutral_surface(h):
    layer = motion.estimate(h, *photo(h, stretch=.14))
    for bad in (dict(indices=[-1]), dict(indices=[True]), dict(indices=[1.]),
                dict(indices=[123, 123], offsets=[[0., 0., 0.]] * 2),
                dict(indices=[99, 1], offsets=[[0., 0., 0.]] * 2),
                dict(indices=[len(h.V)], offsets=[[0., 0., 0.]]),
                dict(indices=[1], offsets=[[0., np.nan, 0.]]),
                dict(indices=[1], offsets=[[.21, 0., 0.]]),
                dict(topology="other"), dict(schema="view-1")):
        with pytest.raises(ValueError):
            motion.offset(h, {"motion": dict(layer, **bad)})
