"""Generic-head regression cases for reversible detail offsets, in centimetres."""
from dataclasses import replace

import numpy as np
import pytest

from portrait_fit.detail_guard import issues, safe_step
from portrait_fit.head import load_head


@pytest.fixture(scope="module")
def head():
    return load_head()


@pytest.fixture
def params(head):
    return np.zeros(len(head.dV)), np.zeros_like(head.V)


def test_benign_step_is_pure_and_checks_expression_vectors(head, params):
    beta, delta = params
    expression = np.array([.35, .6, .5, .15, .1])
    delta[[1, 468], 2] = .01
    copy = delta.copy()
    assert issues(head, beta, delta, [expression]) == []
    assert safe_step(head, beta, delta, expression) is True
    np.testing.assert_array_equal(copy, delta)


def test_contour_bindings_follow_mirrored_mesh_edges(head):
    from portrait_fit.detail_guard import _LIDS, _LIPS, _LIP_BORDERS, _SKIN
    edges = {tuple(edge) for edge in np.stack((head.F, np.roll(head.F, -1, axis=1)), axis=-1).reshape(-1, 2)}
    for rows in (*_LIDS, _LIPS, _LIP_BORDERS):
        for row in rows:
            assert all(edge in edges for edge in zip(row, row[1:]))
            assert (np.diff(head.V[row, 0]) > 0).all()
    for a, b in zip(*_LIDS):
        np.testing.assert_allclose(head.V[a] * [-1, 1, 1], head.V[b[::-1]], atol=1e-5)
    for row in (*_LIPS, *_LIP_BORDERS):
        np.testing.assert_allclose(head.V[row] * [-1, 1, 1], head.V[row[::-1]], atol=1e-5)
    for (upper, lower), skin in zip(_LIDS, _SKIN):
        surface = head.F[np.isin(head.F, skin).any(axis=1)]
        assert np.isin(upper + lower, surface).all()


@pytest.mark.parametrize("index,axis,step,reason", [
    (0, 1, .08, "triangle_flip"),
    (47, 2, -.06, "eye_penetration"),
    (2256, 2, -.06, "eye_penetration"),
    (487, 1, .12, "lip_seam"),
    (2667, 1, .12, "lip_seam"),
])
def test_catches_changes_missed_by_the_quad_and_center_checks(head, params, index, axis, step, reason):
    beta, delta = params
    delta[index, axis] = step
    assert not any(head.surface_issues(head.V + delta).values())
    assert reason in issues(head, beta, delta)
    assert safe_step(head, beta, delta) is False


def test_nearly_collapsed_triangle_without_reversal(head, params):
    beta, delta = params
    delta[0] = .95 * (head.V[1408] - head.V[0])
    assert "triangle_area" in issues(head, beta, delta)


def test_eye_collision_between_vertices(head, params):
    beta, delta = params
    center = head.eyes[0]
    line = head.V[[44, 47]] - center
    target = line / np.linalg.norm(line, axis=1)[:, None] * (head.eye_radius + .0001)
    assert (np.linalg.norm(target, axis=1) > head.eye_radius).all()
    assert np.linalg.norm(target.mean(axis=0)) < head.eye_radius - .008
    delta[[44, 47]] = target - line
    assert "eye_penetration" in issues(head, beta, delta)


def test_mild_existing_corner_fold_does_not_hide_a_new_lid_crossing(head, params):
    beta, delta = params
    beta[head.shape_names.index("cheek_width")] = -1.5
    base = head.deform(beta)
    assert base[18, 0] < base[21, 0]
    delta[50, 1] = .8
    assert "lid_seam" in issues(head, beta, delta)


@pytest.mark.parametrize("preexisting", [True, False])
def test_equal_lip_x_does_not_hide_a_crossing_elsewhere(head, params, preexisting):
    beta, delta = params
    if preexisting:
        base = head.V.copy()
        base[419, 0] = base[418, 0]
        head = replace(head, V=base)
    else:
        delta[419, 0] = head.V[418, 0] - head.V[419, 0]
    delta[487, 1] = .12
    reasons = issues(head, beta, delta)
    assert "lip_seam" in reasons
    assert ("lip_order" in reasons) == (not preexisting)
    assert not safe_step(head, beta, delta)


def test_each_of_two_knots_at_same_x_keeps_its_own_height(head, params):
    beta, delta = params
    base = head.V.copy()
    base[419, 0] = base[418, 0]
    delta[418, 1] = -.13
    assert "lip_seam" in issues(replace(head, V=base), beta, delta)


def test_each_expression_uses_its_own_base_and_neutral_is_always_checked(head, params):
    beta, delta = params
    delta[47, 2] = -.039
    squint = np.zeros(len(head.dE))
    squint[head.expression_names.index("squint")] = .8
    assert safe_step(head, beta, delta)
    assert "eye_penetration" in issues(head, beta, delta, iter([squint]))
    delta[:] = 0
    delta[487, 1] = .12
    jaw = np.zeros_like(squint)
    jaw[head.expression_names.index("jaw_open")] = .6
    assert "lip_seam" in issues(head, beta, delta, [jaw])


def test_fitted_eye_centers_and_existing_contacts(head, params):
    beta, delta = params
    beta[head.shape_names.index("eye_depth")] = 1.
    delta[47, 2] = -.039
    assert "eye_penetration" in issues(head, beta, delta)
    beta[head.shape_names.index("eye_depth")] = -1.
    assert safe_step(head, beta, delta)
    # A pre-existing squint or an inside socket wall cannot veto a lip edit.
    delta[:] = 0
    delta[468, 2] = .01
    beta[:] = 0
    beta[head.shape_names.index("eye_opening")] = -3.
    assert head.surface_issues(head.deform(beta))["closed_lids"]
    assert safe_step(head, beta, delta)


@pytest.mark.parametrize("index,axis,step,reason", [
    (50, 1, .8, "lid_seam"),
    (473, 0, .25, "lip_order"),
    (481, 2, .16, "lip_depth"),
    (466, 1, -.85, "lip_border_seam"),
    (486, 1, 1.2, "lip_border_seam"),
    (493, 1, .10, "inverted_lips"),
])
def test_contours_and_existing_surface_checks(head, params, index, axis, step, reason):
    beta, delta = params
    delta[index, axis] = step
    assert reason in issues(head, beta, delta)


@pytest.mark.parametrize("bad", ["shape", "nan", "beta", "expression"])
def test_invalid_inputs_fail_closed(head, params, bad):
    beta, delta = params
    expressions = ()
    if bad == "shape":
        delta = delta[:-1]
    elif bad == "nan":
        delta[1, 0] = np.nan
    elif bad == "beta":
        beta[0] = np.inf
    else:
        expressions = [np.zeros(len(head.dE) + 1)]
    assert issues(head, beta, delta, expressions)
    assert safe_step(head, beta, delta, expressions) is False
