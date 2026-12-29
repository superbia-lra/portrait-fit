"""Regressions for independent expression controls on a frozen photo surface."""
from copy import deepcopy
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from portrait_fit import link_guard
from portrait_fit.head import load_head


@pytest.fixture(scope="module")
def h():
    return load_head()


@pytest.fixture
def inputs(h):
    return np.zeros(len(h.dV)), {"expression": [0.] * len(h.dE)}, np.zeros_like(h.V)


def test_pose_uses_the_actual_expression_only(h, inputs):
    beta, view, d = inputs
    posed = dict(expression=[.45, .8, .25, .15, .12])
    d[2561, 2] = .08
    assert link_guard.step(h, beta, view, d)
    assert not link_guard.step(h, beta, posed, d)
    assert link_guard.issues(h, beta, posed, {"fold": d}) == ["crease"]
    # The converse matters too. An expression-only layer must not be vetoed
    # by a closed neutral mouth that is not present in the photograph.
    d[:] = 0.
    d[487, 2] = -.05
    assert not link_guard.step(h, beta, view, d)
    assert link_guard.safe(h, beta, posed, {"mouth": d})


def test_manual_pose_and_motion_compose_once_and_linkage_is_ignored(h, inputs):
    beta, view, d = inputs
    d[2561, 2] = .08
    view["linkage"] = {"schema": "deliberately ignored"}
    pose = dict(schema="view-1", topology=h.fingerprint, indices=[2561],
                offsets=[[0., 0., .01]])
    action = dict(pose, schema="motion-1")
    assert link_guard.step(h, beta, dict(view, pose=pose), d)
    assert link_guard.step(h, beta, dict(view, motion=action), d)
    view.update(pose=pose, motion=action)
    saved = deepcopy(view)
    proposal = d.copy()
    assert not link_guard.step(h, beta, view, d)
    assert not link_guard.safe(h, beta, view, {"fold": d})
    manual = replace(h, V=h.V - .125*d)
    assert link_guard.safe(manual, beta, view, {"fold": d})
    assert view == saved
    np.testing.assert_array_equal(d, proposal)


def test_subsets_cannot_hide_unsafe_overlaps_behind_cancellation(h, inputs):
    beta, view, d = inputs
    d[2561, 2] = .05
    parts = {"cheek": d, "fold": d, "mouth": -d}
    assert all(link_guard.step(h, beta, view, field) for field in parts.values())
    assert link_guard.step(h, beta, view, sum(parts.values()))
    assert "crease" in link_guard.issues(h, beta, view, parts)
    assert not link_guard.safe(h, beta, view, parts)
    assert link_guard.issues(h, beta, view, dict(reversed(list(parts.items())))) == ["crease"]


def test_limit_is_euclidean_per_vertex_and_applies_to_every_subset(h, inputs):
    beta, view, d = inputs
    weight = np.clip((-h.V[:, 1] - 7.) / 3., 0., 1.)
    d[:, 0] = .12 * weight
    e = np.zeros_like(d)
    e[:, 1] = .16 * weight
    assert link_guard.step(h, beta, view, d + e)
    e[:, 1] = .161 * weight
    assert not link_guard.step(h, beta, view, d + e)
    parts = {"fold": d, "cheek": e, "mouth": -d}
    assert link_guard.step(h, beta, view, sum(parts.values()))
    assert link_guard.issues(h, beta, view, parts) == ["displacement_limit"]
    assert not link_guard.safe(h, beta, view, parts)


@pytest.mark.parametrize("level", [.25, .5, .75])
def test_intermediate_eye_contact_when_endpoints_are_clear(h, inputs, level):
    beta, view, d = inputs
    # A tiny synthetic sphere isolates a single contact along a rigid
    # translation. No stretch, crease or contour-order change is involved.
    d[:, 2] = .20
    centers = h.eyes.copy()
    centers[0] = h.V[47] + level*d[47]
    model = replace(h, eyes=centers, eye_radius=.02)
    assert link_guard.step(model, beta, view, d)
    assert not link_guard.step(model, beta, view, level*d)
    assert link_guard.issues(model, beta, view, {"eyes": d}) == ["eye_penetration"]
    assert not link_guard.safe(model, beta, view, {"eyes": d})


def test_four_regions_visit_independent_mixed_settings(h, inputs, monkeypatch):
    beta, view, d = inputs
    parts = {}
    ids = [47, 2561, 1543, 487]
    for name, vertex in zip(("eyes", "fold", "cheek", "mouth"), ids):
        field = d.copy()
        field[vertex, 2] = .001
        parts[name] = field
    seen = set()
    prepare = link_guard._prepare

    def inspect(model, base, centers, moved):
        check = prepare(model, base, centers, moved)

        def record(edited):
            seen.add(tuple(np.round((edited[ids, 2]-base[ids, 2])/.001, 5)))
            return check(edited)
        return record

    monkeypatch.setattr(link_guard, "_prepare", inspect)
    assert link_guard.safe(h, beta, view, parts)
    expected = set(product((0., .5, 1.), repeat=4))
    for strength in (.25, .75):
        expected.update(product((0., strength), repeat=4))
    assert seen == expected - {(0.,) * 4}


@pytest.mark.parametrize("vertex, axis, distance, code", [
    (47, 2, -.06, "eye_penetration"), (2256, 2, -.06, "eye_penetration"),
    (487, 1, .12, "lip_seam"), (481, 2, .16, "lip_depth"),
    (0, 1, .08, "triangle_flip"), (2728, 2, -.08, "crease"),
])
def test_local_contact_and_strain_codes(h, inputs, vertex, axis, distance, code):
    beta, view, d = inputs
    d[vertex, axis] = distance
    assert code in link_guard.issues(h, beta, view, {"mouth": d})
    assert link_guard.step(h, beta, view, d) is False


def test_anisotropic_contraction_without_face_flip(h, inputs):
    beta, view, d = inputs
    d[3508] = .78*(h.V[2673] - h.V[3508])
    assert link_guard.issues(h, beta, view, {"cheek": d}) == ["shear"]


def test_existing_closed_lid_may_stay_or_improve_but_not_worsen(h, inputs):
    beta, view, d = inputs
    beta[h.shape_names.index("eye_opening")] = -3.
    assert h.surface_issues(h.deform(beta))["closed_lids"] == 2
    d[2561, 2] = .001
    assert link_guard.safe(h, beta, view, {"fold": d})
    d[0, 1] = -.0001
    assert "closed_lids" in link_guard.issues(h, beta, view, {"eyes": d})
    assert link_guard.safe(h, beta, view, {"eyes": -d})


@pytest.mark.parametrize("bad", ["key", "zero", "dtype", "bool", "size", "nan", "beta",
                                 "expression", "missing", "motion", "pose", "parts"])
def test_malformed_input_fails_closed(h, inputs, bad):
    beta, view, d = inputs
    d[1543, 2] = .002
    parts = {"cheek": d}
    if bad == "key":
        parts = {"nose": d}
    elif bad == "zero":
        d[:] = 0.
    elif bad == "dtype":
        parts["cheek"] = d.astype(str)
    elif bad == "bool":
        parts["cheek"] = d.astype(bool)
    elif bad == "size":
        parts["cheek"] = d[:-1]
    elif bad == "nan":
        d[4, 2] = np.nan
    elif bad == "beta":
        beta[2] = np.inf
    elif bad == "expression":
        view["expression"] = view["expression"][:-1]
    elif bad == "missing":
        view.clear()
    elif bad in ("motion", "pose"):
        view[bad] = {"topology": "other"}
    elif bad == "parts":
        parts = None
    assert link_guard.issues(h, beta, view, parts) == ["invalid_input"]
    assert link_guard.safe(h, beta, view, parts) is False
    if bad not in ("key", "zero", "parts"):
        assert not link_guard.step(h, beta, view, parts["cheek"])


def test_identity_still_requires_a_valid_old_snapshot(h, inputs):
    beta, view, d = inputs
    assert link_guard.step(h, beta, view, d)
    assert link_guard.safe(h, beta, view, {})
    view["expression"][0] = np.nan
    assert not link_guard.step(h, beta, view, d)
    assert not link_guard.safe(h, beta, view, {})
