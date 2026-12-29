"""Independent, synthetic observations of the optional neutral brow layer."""
from dataclasses import replace

import numpy as np
import pytest

from portrait_fit import appearance
from portrait_fit.camera import intrinsics, project
from portrait_fit.head import load_head


HEAD = load_head()
BETA = np.zeros(len(HEAD.dV))
LEFT = [336, 296, 334, 293, 300, 285, 295, 282, 283, 276]
RIGHT = [107, 66, 105, 63, 70, 55, 65, 52, 53, 46]


def photo(group, *, known=True, raise_both=0., lift=0., left_lift=0.):
    """Lift is a residual in screen pixels, independent of the expression."""
    expression = np.zeros(len(HEAD.dE))
    expression[HEAD.expression_names.index("brow_raise")] = raise_both
    view = dict(K=intrinsics(800, 950, 1720), R=np.diag([1., -1., -1.]), t=[0., 0., 72.],
                yaw=0., expression=expression, used_ids=LEFT+RIGHT)
    xy = np.zeros((478, 2))
    xy[HEAD.ids] = project(HEAD.anchors(HEAD.deform(BETA, expression)),
                           view["K"], view["R"], view["t"])
    xy[LEFT+RIGHT, 1] -= lift
    xy[LEFT, 1] -= left_lift
    row = dict(xy=xy, weights=np.ones(478), group=group, asymmetry_allowed=known,
               transform={"mirror": False if known else None})
    return view, row


def fit(*photos, head=HEAD, legacy=False):
    views = [dict(v, index=i) for i, (v, _) in enumerate(photos)]
    rows = [r for _, r in photos]
    method = appearance.old_brows if legacy else appearance.brows
    return method(head, BETA, views, rows)


def height_difference(guide):
    v = guide["V"]
    return v[v[:, 0] > 0., 1].mean() - v[v[:, 0] < 0., 1].mean()


def test_only_consistent_paired_independent_sessions_allow_lateral_detail():
    one, two = photo("first", left_lift=5.), photo("second", left_lift=5.)
    assert height_difference(fit(one, two)) > .07
    assert abs(height_difference(fit(one, one))) < 1.e-6
    assert abs(height_difference(fit(one, photo("unknown", left_lift=5.)))) < 1.e-6
    assert abs(height_difference(fit(one, photo("second", known=False, left_lift=5.)))) < 1.e-6
    assert abs(height_difference(fit(one, photo("second", left_lift=-5.)))) < 1.e-6
    assert abs(height_difference(fit(one, two, legacy=True))) < 1.e-6


@pytest.mark.parametrize("alias", ["  day1 ", " UNKNOWN ", "  ", None])
def test_group_aliases_and_unknowns_cannot_establish_asymmetry(alias):
    guide = fit(photo("Day1", left_lift=5.), photo(alias, left_lift=5.))
    assert abs(height_difference(guide)) < 1.e-6


@pytest.mark.parametrize("group,alias", [("Day1", " day1 "), ("unknown", " UNKNOWN ")])
def test_aliases_also_share_one_session_budget_for_the_symmetric_curve(group, alias):
    first, second = photo(group), photo("Day2", lift=6.)
    balanced = fit(first, second)
    repeated = fit(first, second, photo(alias))
    np.testing.assert_allclose(repeated["V"], balanced["V"], atol=1.e-6)


def test_group_balance_resists_a_burst_and_large_expression_residuals():
    first, second = photo("day1"), photo("day2", lift=4.)
    balanced = fit(first, second)
    burst = fit(first, second, second, second, second)
    np.testing.assert_allclose(burst["V"], balanced["V"], atol=1.e-6)
    assert burst["views"] == 5
    raised = photo("day3", raise_both=1.1, lift=13., left_lift=4.)
    # Expression transfer alone cannot undo the extra residual.
    clean = fit(first)
    np.testing.assert_allclose(fit(first, raised)["V"], clean["V"], atol=.04)
    np.testing.assert_allclose(fit(photo("day1", raise_both=.5))["V"], clean["V"], atol=.01)


def test_a_burst_of_expressions_cannot_overrule_a_relaxed_frame_in_its_session():
    clean = photo("one")
    raised = photo("one", raise_both=1.1, lift=13.)
    np.testing.assert_allclose(fit(clean, *([raised]*15))["V"], fit(clean)["V"], atol=.04)
    # A posed-only session still provides a neutralized, symmetric fallback.
    assert fit(raised) is not None


def test_narrowing_the_observed_band_and_raising_its_arch_changes_the_guide():
    clean = fit(photo("one"))
    view, row = photo("one")
    for ids in (LEFT, RIGHT):
        upper, lower = row["xy"][ids[:5]], row["xy"][ids[5:]]
        row["xy"][ids[:5]] = .75*upper + .25*lower
        row["xy"][ids[5:]] = .25*upper + .75*lower
        row["xy"][[ids[2], ids[7]], 1] -= 6.
    changed = fit((view, row))
    before, after = (g["V"].reshape(2, -1, 5, 3)[0, :, :, 1] for g in (clean, changed))
    assert np.ptp(after, axis=1).mean() < .8*np.ptp(before, axis=1).mean()
    assert after[31, 2] > before[31, 2]+.15
    assert abs(after[0, 2]-before[0, 2]) < .06


@pytest.mark.parametrize("missing", ["used_ids", "weights", "status"])
def test_hidden_points_do_not_vote_for_shape_or_asymmetry(missing):
    one, two = photo("first", left_lift=6.), photo("second", left_lift=6.)
    view, row = two
    if missing == "used_ids":
        view["used_ids"] = RIGHT
    elif missing == "weights":
        row["weights"][LEFT] = 0.
    else:
        row["status"] = "skip"
    assert abs(height_difference(fit(one, two))) < 1.e-6
    if missing == "status":
        assert fit(two) is None
    else:
        # A hidden, displaced side must not contaminate the visible one.
        np.testing.assert_allclose(fit(two)["V"], fit(photo("clean"))["V"], atol=1.e-5)


def test_export_has_tapered_thin_ribbons_on_each_actual_skin_surface():
    # Manual sculpting need not be symmetric. A mirrored mesh floats on one side.
    sculpt = HEAD.V.copy()
    sculpt[sculpt[:, 0] > .5, 2] += .16
    h = replace(HEAD, V=sculpt)
    result = fit(photo("one"), head=h)
    assert set(result) == {"V", "F", "views"}
    v, f = result["V"], result["F"]
    assert f.dtype == np.int32 and f.min() == 0 and f.max() == len(v)-1
    normals = np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]])
    assert np.all(normals[:, 2] > 0.)
    for sign in (-1., 1.):
        side = v[sign*v[:, 0] > 0.]
        widths = np.ptp(side.reshape(-1, 5, 3)[:, :, 1], axis=1)
        assert .2 < widths.max() <= .5
        assert 0. < widths[-1] < widths[0] < widths.max() * .55
        assert widths[-1] < widths.max() * .12
    tri = np.vstack([h.F[:, [0, 1, 2]], h.F[:, [0, 2, 3]]])
    screen = np.column_stack([sculpt[:, :2], 1.e6-sculpt[:, 2]])
    skin = appearance.intersect(tri, screen, sculpt, v[:, :2])
    clearance = v[:, 2] - skin[:, 2]
    assert np.all((clearance > 0.) & (clearance < .055))
