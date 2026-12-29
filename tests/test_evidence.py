"""No photographs required. Do not confuse fit residuals with held-out evidence."""
import copy
import json
import numpy as np
import pytest

from portrait_fit.camera import intrinsics, project
from portrait_fit.head import load_head

H = load_head()


def data():
    K = intrinsics(800, 1000, 1750)
    R, t = np.diag([1., -1., -1.]), np.array([0., 0., 67.])
    view = dict(K=K.tolist(), R=R.tolist(), t=t.tolist(), expression=[0.]*len(H.dE))
    xy, w = np.zeros((478, 2)), np.zeros(478)
    xy[H.ids] = project(H.L, K, R, t)
    w[H.ids] = 1
    row = {"status":"ok", "xy":xy.tolist(), "weights":w.tolist(), "width":800, "height":1000}
    return view, row


def test_reference_scale_locked_before_visibility():
    from portrait_fit.evidence import height, compare
    view, row = data()
    h = height(row)
    assert h > 250
    left = {1: 1., 4: 1., 152: 120.}
    right = {1: 2., 4: 2., 94: 3.}
    report = compare(left, right, [1, 4, 94, 152], h)
    assert report["common"] == 2 and report["planned"] == 4
    assert report["lost"] == [152] and report["gained"] == [94]
    assert report["base"]["median_px"] == 1 and report["candidate"]["median_px"] == 2
    assert report["candidate"]["median_over_h"] == pytest.approx(2 / h)
    row["weights"][152] = 0
    assert height(row) is None
    assert compare(left, right, list(left), None)["candidate"]["median_over_h"] is None
    assert compare({}, {}, list(left), None)["candidate"]["median_px"] is None


def test_locked_evaluation_excludes_alignment_and_detects_regression():
    from portrait_fit.evidence import review_view, CHECK_ROLES
    from scipy.spatial.transform import Rotation
    view, row = data()
    # Use an oblique shot for sensitivity to depth. A frontal camera barely
    # responds to pure forward translation near the optical axis.
    R = np.asarray(view["R"]) @ Rotation.from_euler("y", 37., degrees=True).as_matrix()
    view["R"] = R.tolist()
    targets = np.asarray(row["xy"])
    targets[H.ids] = project(H.L, view["K"], R, view["t"])
    row["xy"] = targets.tolist()
    base = np.zeros(len(H.dV))
    beta = base.copy()
    beta[H.shape_names.index("nose_depth")] = 1.6
    report = review_view(H, row, base, view, beta, view, check=True)
    assert set(report["regions"]) <= set(CHECK_ROLES)
    assert set(report["ids"]).isdisjoint(H.ids[np.isin(H.roles, ["corner","bridge","lid","lip"])])
    assert report["regions"]["nose"]["base"]["median_px"] < 1e-4
    assert report["regions"]["nose"]["candidate"]["median_px"] > 1.
    assert report["all"]["common"] > 10
    assert "similarity" not in report
    json.dumps(report, allow_nan=False)
    before = copy.deepcopy(report)
    row["xy"][468] = [1e7, -4e7]
    assert review_view(H, row, base, view, beta, view, check=True) == before


def test_development_report_counts_missing_and_opposing_views():
    from portrait_fit.evidence import coverage
    front = dict(yaw=3., regions={"nose":{"candidate_valid":4}, "chin":{"candidate_valid":3}})
    hidden = dict(yaw=-75., regions={"nose":{"candidate_valid":0}, "chin":{"candidate_valid":2}})
    assert coverage([front])["nose"]["depth_supported"] is False
    assert coverage([front, hidden])["nose"]["depth_supported"] is False
    assert coverage([front, hidden])["chin"]["depth_supported"] is True
    assert coverage([hidden, hidden])["chin"]["depth_supported"] is False


def test_curve_pair_resampled_without_vertex_density_bias():
    from portrait_fit.evidence import curve_error
    a = np.array([[1.,2.],[2.,2.],[2.1,2.],[6.,2.]])
    b = np.array([[1.,4.],[6.,4.]])
    assert curve_error(a,b)["mean_px"] == pytest.approx(2)
    assert curve_error(b,a)["p90_px"] == pytest.approx(2)
    assert curve_error(a,a[:1]) is None


def test_large_residuals_still_score_but_cannot_claim_depth():
    from portrait_fit.evidence import coverage, review_view
    v,r = data()
    b = np.zeros(len(H.dV))
    bad = dict(v,large_residual_ids=H.ids[H.roles=="nose"].tolist())
    before = review_view(H,r,b,v,b,v,check=False)
    after = review_view(H,r,b,v,b,bad,check=False)
    after["yaw"] = 50.
    assert after["regions"]["nose"]["common"] == before["regions"]["nose"]["common"]
    assert after["regions"]["nose"]["reliable"] == 0
    assert not coverage([before,after])["nose"]["depth_supported"]

