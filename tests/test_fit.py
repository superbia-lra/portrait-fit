"""Independent, synthetic camera fixtures. No photographs are needed."""
import json

import numpy as np
import pytest

from portrait_fit.evidence import ALIGN_ROLES, CHECK_ROLES
from portrait_fit.fit import align, fit
from portrait_fit.head import load_head
from portrait_fit.surface import visible


@pytest.fixture(scope="module")
def head():
    return load_head()


def subject(h):
    controls = {"nose_depth": 1.4, "chin_depth": -1.3, "eye_spacing": .6,
                "mouth_width": -.55, "jaw_width": .6, "cheek_depth": -.5}
    return np.array([controls.get(key, 0.) for key in h.shape_names])


def observations(h, angles=(0, -45, 45), smiles=()):
    rows, cameras = [], []
    for i, angle in enumerate(angles):
        a = np.deg2rad(angle)
        R = np.array([[np.cos(a), 0., -np.sin(a)], [0., -1., 0.],
                      [-np.sin(a), 0., -np.cos(a)]])
        t = np.array([1.1, -1.6, 58. + i * 2])
        f = 1320. + 75 * i
        K = np.array([[f, 0., 479.5], [0., f, 399.5], [0., 0., 1.]])
        e = np.zeros(len(h.dE))
        if i in smiles:
            e[1] = .9
        v = h.deform(subject(h), e)
        # Independent pixel calculation. Silhouettes are not anatomical points.
        p = (h.anchors(v) @ R.T + t) @ K.T
        use = visible(h, v, K, R, t) & (h.roles != "outline")
        xy = np.zeros((478, 2))
        xy[h.ids] = p[:, :2] / p[:, 2:]
        w = np.zeros(478)
        w[h.ids[use]] = 1.
        rows.append(dict(width=960, height=800, status="ok", group="studio",
                         weights=w.tolist(), xy=xy.tolist()))
        cameras.append(dict(K=K.tolist(), R=R.tolist(), t=t.tolist()))
    return rows, cameras


def test_known_cameras_recover_nose_and_chin_depth(head):
    rows, cameras = observations(head)
    result = fit(rows, head=head, cameras=cameras)
    json.dumps(result, allow_nan=False)
    assert result["converged"] and result["method"] == "joint"
    assert [v["index"] for v in result["views"]] == [0, 1, 2]
    for camera, base, view in zip(cameras, result["base_views"], result["views"]):
        for key, value in camera.items():
            np.testing.assert_allclose(view[key], value, atol=1e-10)
            np.testing.assert_allclose(base[key], value, atol=1e-10)
        np.testing.assert_array_equal(base["expression"], np.zeros(5))
    truth = head.deform(subject(head))
    height = np.ptp(truth[:, 1])
    target = head.anchors(truth)[np.isin(head.ids, [1, 152]), 2]
    actual = head.anchors(head.deform(result["beta"]))[np.isin(head.ids, [1, 152]), 2]
    assert np.all(np.abs(target - actual) < .01 * height)
    assert np.any(np.abs(target - (actual + [.03 * height, 0.])) > .01 * height)
    assert result["diagnostics"]["depth_supported"]
    front = fit(rows[:1], head=head, cameras=cameras[:1])
    assert front["converged"] and not front["diagnostics"]["depth_supported"]


def test_reversing_visibilities_can_relax_without_claiming_smaller_raw_step():
    from portrait_fit.fit import _relax
    beta=np.array([.1,.2,.3])
    old=np.zeros((1,12)); old[0,5]=70.
    moved=old.copy()
    moved[0,5]=72.
    a,p,delta,factor=_relax(beta,old,beta+[.2,0.,0.],moved,np.array([-.22,0.,0.]))
    np.testing.assert_allclose(a,[.2,.2,.3])
    assert p[0,5]==71 and factor==.5
    np.testing.assert_allclose(delta,[.2,0.,0.])
    assert _relax(beta,old,beta+.1,moved,np.ones(3))[-1]==1.
    assert _relax(beta,old,beta+.1,moved,None)[-1]==1.
    old[0,0]=3.14
    moved[0,0]=-3.14
    assert _relax(beta,old,beta+.1,moved,-np.ones(3))[-1]==1.
    # A step at a coefficient limit must not be hidden behind averaging.
    assert _relax(beta,old,beta+[2.9,0.,0.],old,-np.ones(3))[-1]==1.


def test_repeated_outline_contact_hops_can_be_downweighted_without_deleting_points():
    from types import SimpleNamespace
    from portrait_fit.fit import _contact_hops
    old=SimpleNamespace(ids=np.array([288,397,23,9]),xyz=np.zeros((4,3)))
    new=SimpleNamespace(ids=np.array([397,50,288,23]),
                        xyz=np.array([[1.,0.,0.],[1.,4.,0.],[0.,0.,1.04],[0.,.05,0.]]))
    assert set(_contact_hops(old,new))=={288,397}
    assert new.ids.tolist()==[397,50,288,23]
    assert not _contact_hops(new,new)


def test_duplicate_iris_and_occluded_points_cannot_reweight_solution(head):
    rows, cameras = observations(head)
    original = fit(rows, head=head, cameras=cameras)
    for row in rows:
        for k in range(478):
            if not row["weights"][k] or k >= 468:
                row["xy"][k] = [987., -123.]
            if k >= 468:
                row["weights"][k] = 1.
    repeated = fit(rows + rows[:1] * 5, head=head, cameras=cameras + cameras[:1] * 5)
    assert repeated["converged"] and len(repeated["skipped"]) == 5
    np.testing.assert_array_equal(original["beta"], repeated["beta"])
    assert original["views"] == repeated["views"]


def test_alignment_never_reads_held_out_coordinates_weights_or_scale(head):
    rows, _ = observations(head, (31,))
    controls = subject(head)
    expected = align(rows, controls, head=head, roles=ALIGN_ROLES)
    assert len(expected) == 1
    allowed = set(head.ids[np.isin(head.roles, ALIGN_ROLES)].tolist())
    assert set(expected[0]["used_ids"]) <= allowed
    for k in head.ids[np.isin(head.roles, CHECK_ROLES)]:
        rows[0]["xy"][k] = [-10000., 20000.]
        rows[0]["weights"][k] = 1000.
    assert expected == align(rows, controls, head=head, roles=ALIGN_ROLES)

    class Restricted:
        def __init__(self, values):
            self.values = values

        def __getitem__(self, index):
            assert index in allowed
            return self.values[index]

    for field in ("xy", "weights"):
        rows[0][field] = Restricted(rows[0][field])
    assert expected == align(rows, controls, head=head, roles=ALIGN_ROLES)


def test_unknown_cameras_keep_sparse_profile_and_separate_smile(head):
    rows, _ = observations(head, (0, 9, -77), smiles=(0, 1))
    profile = rows[-1]
    profile["source"] = "manual_sparse"
    keep = head.ids[np.isin(head.roles, ["corner", "nose", "bridge", "chin", "lip"])]
    profile["weights"] = [w if k in keep else 0. for k, w in enumerate(profile["weights"])]
    result = fit([dict(status="skip", reason="no_face")] + rows, head=head)
    assert result["converged"], result["diagnostics"]
    assert [v["index"] for v in result["views"]] == [1, 2, 3]
    assert len(result["diagnostics"]["branches"]) == 3
    front, _, side = result["views"]
    assert abs(front["yaw"]) < 5. and side["yaw"] < -60.
    assert front["expression"][1] > .4 and abs(side["expression"][1]) < .35
    assert set(side["used_ids"]) <= set(keep)
    assert not set(head.ids[(head.roles == "corner") & (head.L[:, 0] > 0)]) & set(side["used_ids"])
    json.dumps(result, allow_nan=False)
    assert result["diagnostics"]["depth_supported"]
    frontal_only = fit(rows[:2], head=head, focal_scales=(1.4,))
    assert frontal_only["converged"] and not frontal_only["diagnostics"]["depth_supported"]


def test_no_usable_observations_timeout_and_budget_exhaustion_are_failures(head):
    rows, cameras = observations(head, (0,))
    for result in (fit([], head=head), fit(rows, head=head, timeout=0.),
                   fit(rows, head=head, cameras=cameras, max_rounds=1)):
        assert not result["converged"] and result["method"] == "failed"
        assert result["beta"] is None and result["views"] == []
        assert result["diagnostics"]["reason"]
        json.dumps(result, allow_nan=False)
    assert align(rows, subject(head), head=head, roles=()) == []
    assert align(rows, subject(head), head=head, timeout=0.) == []


def test_rotated_moving_surface_and_robust_jacobian(head):
    from portrait_fit.fit import Surface, _prepare
    beta = subject(head)
    rows, cameras = observations(head, (22,))
    row = rows[0]
    for k in head.ids[head.roles == "outline"]:
        row["weights"][k] = 1.
    row["xy"][1][0] += 65.  # Exercise non-quadratic radial loss as well.
    obs, _ = _prepare(rows, head, head.V, None, (None,), cameras, np.inf)
    b = Surface(head).block(obs[0], beta, obs[0].best)
    assert set(b.ids) & set(head.ids[head.roles == "outline"])
    params = np.r_[beta, obs[0].best]

    def evaluate(x):
        return b.evaluate(x[:len(beta)], x[len(beta):])

    residual, jacobian = evaluate(params)
    assert jacobian.shape == (len(residual), len(params))
    for i in range(len(params)):
        offset = np.zeros_like(params)
        offset[i] = 1.e-6
        numerical = (evaluate(params + offset)[0] - evaluate(params - offset)[0]) / 2.e-6
        np.testing.assert_allclose(numerical, jacobian[:, i], rtol=1.e-5, atol=1.e-6)


def test_repeated_pixels_are_skipped_even_with_edited_landmarks(head):
    rows, cameras = observations(head, (0, -45))
    rows[0]["pixel_hash"] = rows[1]["pixel_hash"] = "same-pixel-source"
    result = fit(rows, head=head, cameras=cameras)
    assert result["converged"]
    assert [v["index"] for v in result["views"]] == [0]
    assert result["skipped"] == [dict(index=1, reason="duplicate")]
    assert not result["diagnostics"]["depth_supported"]


def test_outlier_retained_in_raw_diagnostics_without_derailing_pose(head):
    rows, _ = observations(head)
    rows[0]["xy"][33] = [910., 790.]
    result = fit(rows, head=head, focal_scales=(1.4,))
    assert result["converged"] and len(result["views"]) == 3
    front = result["views"][0]
    assert abs(front["yaw"]) < 5.
    assert 33 in front["used_ids"] and 33 in front["large_residual_ids"]


@pytest.mark.parametrize("angle", [-60, 60])
@pytest.mark.parametrize("calibrated", [True, False])
def test_occluded_far_eye_cannot_change_scale_pose_or_identity(head, angle, calibrated):
    rows, cameras = observations(head, (0, angle))
    camera_args = {"cameras": cameras} if calibrated else {}
    far = head.ids[np.isin(head.roles, ("corner", "lid", "brow")) & (head.L[:, 0]*angle < 0)]
    assert len(far) == 22 and all(rows[1]["weights"][k] == 0. for k in far)
    for k in far:
        rows[1]["weights"][k] = 1.  # Detector has no point visibility channel.
    first = fit(rows, head=head, **camera_args)
    aligned = align(rows[1:], subject(head), head=head, roles=ALIGN_ROLES)
    for k in far:
        rows[1]["xy"][k][0] -= np.sign(angle)*125.
        assert 0 <= rows[1]["xy"][k][0] < rows[1]["width"]

    class Guarded(list):
        def __getitem__(self, key):
            assert key not in far, "occluded orbital point read during initialization"
            return super().__getitem__(key)

    for field in ("xy", "weights"):
        rows[1][field] = Guarded(rows[1][field])
    second = fit(rows, head=head, **camera_args)
    assert first["converged"] and second["converged"]
    assert first["diagnostics"]["depth_supported"] and second["diagnostics"]["depth_supported"]
    for result in (first, second):
        side = result["views"][1]
        assert abs(side["yaw"] - angle) < 7.
        assert not set(far) & set(side["used_ids"])
    assert first["views"][1]["robust_scale_px"] == second["views"][1]["robust_scale_px"]
    assert first["beta"] == second["beta"]
    assert first["views"] == second["views"] and first["base_views"] == second["base_views"]
    assert len(aligned) == 1 and not set(far) & set(aligned[0]["used_ids"])
    assert aligned == align(rows[1:], subject(head), head=head, roles=ALIGN_ROLES)


def extreme_expression(head, control, value):
    rows, cameras = observations(head)
    expression = np.zeros(len(head.dE))
    expression[head.expression_names.index(control)] = value
    K, R, t = (np.asarray(cameras[0][key]) for key in ("K", "R", "t"))
    points = head.anchors(head.deform(subject(head), expression))
    pixels = (points @ R.T + t) @ K.T
    for i, p in zip(head.ids, pixels):
        rows[0]["xy"][i] = (p[:2] / p[2]).tolist()
    return rows, cameras


@pytest.mark.parametrize("control,value", [("jaw_open", 1.6), ("smile", 1.9)])
def test_persistent_expression_boundary_is_not_convergence(head, control, value):
    rows, cameras = extreme_expression(head, control, value)
    result = fit(rows, head=head, cameras=cameras)
    assert not result["converged"] and result["beta"] is None
    assert result["diagnostics"]["branches"][0]["reason"] == "repeated_expression_boundary"


def test_alignment_skips_only_the_persistently_saturated_expression(head):
    rows, _ = extreme_expression(head, "smile", 1.9)
    views = align(rows, subject(head), head=head, roles=ALIGN_ROLES)
    assert [v["index"] for v in views] == [1, 2]
    # Both remaining observations have a naturally closed jaw.
    assert all(v["expression"][0] < .05 for v in views)


@pytest.mark.parametrize("excluded", [CHECK_ROLES, ("nose",), ("chin",)])
def test_angular_spread_without_target_regions_does_not_support_depth(head, excluded):
    rows, cameras = observations(head)
    for row in rows:
        for i in head.ids[np.isin(head.roles, excluded)]:
            row["weights"][i] = 0.
    result = fit(rows, head=head, cameras=cameras)
    assert result["converged"]
    assert not result["diagnostics"]["depth_supported"]
    assert result["diagnostics"]["depth_by_region"] == {
        region: region not in excluded for region in ("nose", "chin")
    }


def test_side_outliers_remain_in_raw_evidence_but_cannot_support_depth(head):
    rows, cameras = observations(head, (0, 45))
    targets = set(head.ids[np.isin(head.roles, ("nose", "chin"))])
    for i in targets:
        rows[1]["xy"][i] = [50., 50.]
    result = fit(rows, head=head, cameras=cameras)
    assert result["converged"] and len(result["views"]) == 2
    side = result["views"][1]
    raw = targets.intersection(side["used_ids"])
    assert raw and raw.issubset(side["large_residual_ids"])
    assert result["diagnostics"]["depth_by_region"] == {"nose": False, "chin": False}
    assert not result["diagnostics"]["depth_supported"]
