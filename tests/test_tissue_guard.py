"""Synthetic regression cases on the generic mh-head-01 mesh, in cm."""
from dataclasses import replace

import numpy as np
import pytest

from portrait_fit import detail_guard, tissue_guard
from portrait_fit.head import load_head


@pytest.fixture(scope="module")
def head():
    return load_head()


@pytest.fixture
def params(head):
    return np.zeros(len(head.dV)), np.zeros_like(head.V)


_POSE = np.array([.45, .8, .25, .15, .12])


@pytest.mark.parametrize("cx,cy,cz,radius", [
    (3.4, -2.7, 7.5, 2.), (3., -1.5, 7.6, .9),
    (4.4, -4.8, 6.1, 2.5), (1.3, -5.5, 8.5, 1.1),
])
def test_gentle_bilateral_patch_on_prior_layers(head, params, cx, cy, cz, radius):
    beta, delta = params
    beta[head.shape_names.index("cheek_depth")] = .4
    x, y, z = head.V.T
    r2 = (abs(x) - cx)**2 + (y - cy)**2 + (z - cz)**2
    delta[:, 2] = .08 * np.maximum(0., 1. - r2 / radius**2)**2
    assert np.max(delta) > .06
    current = replace(head, V=head.V + .3 * delta)
    before, proposal = current.V.copy(), delta.copy()
    report = tissue_guard.issues(current, beta, delta, [_POSE, .2 * _POSE])
    assert report and all(type(n) is int and n == 0 for n in report.values())
    assert tissue_guard.safe_step(current, beta, delta, _POSE) is True
    np.testing.assert_array_equal(current.V, before)
    np.testing.assert_array_equal(delta, proposal)


def test_anisotropic_collapse_passes_old_area_and_normal_checks(head, params):
    beta, delta = params
    delta[3508] = .78 * (head.V[2673] - head.V[3508])
    assert detail_guard.safe_step(head, beta, delta)
    report = tissue_guard.issues(head, beta, delta)
    assert report["shear"] > 0 and report["crease"] == 0
    assert tissue_guard.safe_step(head, beta, delta) is False


@pytest.mark.parametrize("vertex,step", [(2623, .11), (3729, .11), (2728, -.08)])
def test_crease_including_stationary_neighbor(head, params, vertex, step):
    beta, delta = params
    delta[vertex, 2] = step
    assert detail_guard.safe_step(head, beta, delta)
    report = tissue_guard.issues(head, beta, delta)
    assert report["crease"] > 0
    if vertex == 2728:
        # Only the edge against a stationary triangle gains over 20 degrees.
        assert report["crease"] == 1 and report["shear"] == 0


def test_smoothing_an_existing_fold_is_allowed(head, params):
    beta, delta = params
    delta[3729, 2] = .11
    folded = replace(head, V=head.V + delta)
    assert tissue_guard.safe_step(folded, beta, -delta)
    assert tissue_guard.safe_step(folded, beta, np.zeros_like(delta))


def test_expression_and_baked_action_use_their_own_starting_surface(head, params):
    beta, delta = params
    delta[2561, 2] = .08
    assert tissue_guard.safe_step(head, beta, delta)
    assert detail_guard.safe_step(head, beta, delta, _POSE)
    report = tissue_guard.issues(head, beta, delta, iter([_POSE, _POSE]))
    assert report["crease"] == 1
    assert tissue_guard.safe_step(head, beta, delta, _POSE) is False
    baked = replace(head, V=head.deform(beta, _POSE))
    assert tissue_guard.issues(baked, beta, delta) == report


@pytest.mark.parametrize("vertex,axis,step,code", [
    (47, 2, -.06, "eye_penetration"), (487, 1, .12, "lip_seam"),
    (0, 1, .08, "triangle_flip"),
])
def test_preserves_existing_reason_codes(head, params, vertex, axis, step, code):
    beta, delta = params
    delta[vertex, axis] = step
    assert tissue_guard.issues(head, beta, delta)[code] == 1


@pytest.mark.parametrize("bad", ["shape", "nan", "beta", "pose", "scalar"])
def test_invalid_inputs_fail_even_for_zero_motion(head, params, bad):
    beta, delta = params
    expressions = ()
    if bad == "shape":
        delta = delta[:-1]
    elif bad == "nan":
        delta[0, 2] = np.nan
    elif bad == "beta":
        beta[0] = np.inf
    elif bad == "pose":
        expressions = [_POSE[:-1]]
    else:
        expressions = 123
    assert tissue_guard.issues(head, beta, delta, expressions)["invalid_input"] == 1
    assert tissue_guard.safe_step(head, beta, delta, expressions) is False
