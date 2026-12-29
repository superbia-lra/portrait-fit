"""Synthetic cross sections for the outer zygomatic arch."""
import copy
from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.spatial import cKDTree

from portrait_fit import arch
from portrait_fit.camera import project
from portrait_fit.head import load_head
from test_detail import fixture


H = load_head()
IDS = (234, 454, 93, 323)


def arches(amounts, yaws=(0, 1, -1), *, groups=None, h=H):
    """Project an independently deformed mesh and sample its two scanlines."""
    rows, beta, views = fixture(h, np.zeros_like(h.L), yaws, groups=groups)
    x, y, z = h.V.T
    shape = np.sign(x)*np.exp(-.5*((y+2.)/1.4)**2) * np.clip(z, 0., 1.)
    shape *= (abs(x) > 5.6) & (z < 4.5)
    # Intersections with projected quadrilateral edges, independent of the
    # estimator's field, triangle diagonals, and ray visibility checks.
    edges = np.column_stack([h.F.ravel(), np.roll(h.F, -1, axis=1).ravel()])
    front = (abs(x) > 5.45) & (z > 0.) & (z < 5.)
    edges = edges[front[edges].all(axis=1)]
    for row, view, amount in zip(rows, views, amounts):
        v = h.deform(beta)
        v[:, 0] += amount*shape
        k, r, t = (np.asarray(view[key]) for key in ("K", "R", "t"))
        a, b = project(v, k, r, t)[edges].transpose(1, 0, 2)
        for i, key in enumerate(IDS):
            height = row["xy"][key][1]
            active = (a[:, 1] > height) != (b[:, 1] > height)
            p, q = a[active], b[active]
            xx = p[:, 0]+(height-p[:, 1])*(q[:, 0]-p[:, 0])/(q[:, 1]-p[:, 1])
            row["xy"][key][0] = float(xx.max() if i % 2 else xx.min())
            row["weights"][key] = 1.
            view["used_ids"].append(key)
    return rows, beta, views


@pytest.mark.parametrize("amount", [.13, -.13])
def test_recover_signed_width_at_the_outer_cheek_only(amount):
    # Narrowing the front view clips its contour at the ear (separate
    # regression below). Use two independent genuinely visible views per side.
    angles = (0, 6, -4) if amount>0 else (6, -4, -6, 5)
    rows, beta, views = arches([amount]*len(angles), angles)
    original = copy.deepcopy((rows, views))
    change, info = arch.propose(H, rows, beta, views)
    assert (rows, views) == original
    json.dumps(info, allow_nan=False)
    assert info["reason"] == "accepted", info
    assert info["views"] == info["groups"] == len(angles)
    assert info["folds"] == [len(angles)]*2
    assert info["score"]["points"] == info["genuine_contacts"] >= 8
    assert not info["depth"] and not info["asymmetry"]
    assert info["score"]["mean_mm"][1] < info["score"]["mean_mm"][0]
    x, y, z = H.V.T
    assert .03 < np.max(abs(change)) <= .10
    assert (change[:, 0]*x*amount >= 0).all()
    assert not change[:, 1:].any()
    assert not change[(abs(x) < 5.65) | (y < -3.70) | (y > .12) | (z <= .15) | (z > 4.55)].any()
    assert not H.anchors(change)[H.roles != "outline"].any()
    mirror = cKDTree(H.V).query(H.V*[-1., 1., 1.])[1]
    np.testing.assert_allclose(change[mirror], change*[-1., 1., 1.], atol=1.e-6)


def test_existing_detail_is_the_baseline_and_is_not_applied_twice():
    edited = H.V.copy()
    edited[:, 0] += .08*arch._field(H)
    h = replace(H, V=edited)
    rows, beta, views = arches([0.]*3, h=h)
    assert not arch.propose(h, rows, beta, views)[0].any()


def test_never_sculpt_from_a_burst_alias_duplicates_or_conflicting_groups():
    for groups in (["Day", "day", " DAY "], ["unknown", "A", "unknown"]):
        assert not arch.propose(H, *arches([.13]*3, groups=groups))[0].any()
    rows, beta, views = arches([.13]*3)
    for row in rows:
        row["pixel_hash"] = "repeat"
    assert not arch.propose(H, rows, beta, views)[0].any()
    for changes in ([0.]*3, [.12, 0., 0.], [.13, -.13, 0.]):
        assert not arch.propose(H, *arches(changes))[0].any()


@pytest.mark.parametrize("case", ["occluded", "outlier", "unilateral", "smile", "cropped", "scale"])
def test_reject_unreliable_contacts_and_camera_drift(case):
    rows, beta, views = arches([0. if case == "scale" else .13]*3)
    baseline = arches([0.]*3)[0]
    for row, view, old in zip(rows, views, baseline):
        if case == "occluded":
            row["weights"][454] = 0.
        elif case == "outlier":
            view["large_residual_ids"] = [93]
        elif case == "unilateral":
            for key in (234, 93):
                row["xy"][key] = old["xy"][key]
        elif case == "smile":
            view["expression"][H.expression_names.index("smile")] = .75
        elif case == "cropped":
            row["width"] = 650
        elif case == "scale":
            row["xy"] = ((np.array(row["xy"])-500.)*1.015+500.).tolist()
    change, info = arch.propose(H, rows, beta, views)
    assert not change.any(), info


def test_oblique_views_and_missing_contacts_cannot_support_width(monkeypatch):
    assert not arch.propose(H, *arches([.12]*3, (22, 25, -28)))[0].any()
    monkeypatch.setattr(arch, "clear_rays", lambda *args, **kwargs: np.zeros(4, bool))
    assert not arch.propose(H, *arches([.12]*3))[0].any()


def test_a_candidate_must_keep_all_four_contacts(monkeypatch):
    rows, beta, views = arches([.13]*3)
    original = arch.clear_rays
    neutral = [project(H.V, v["K"], v["R"], v["t"]) for v in views]

    def occlude_after_change(screen, *args, **kwargs):
        flags = original(screen, *args, **kwargs)
        if not any(np.allclose(screen[:, :2], uv, rtol=0., atol=1.e-7) for uv in neutral):
            flags[0] = False
        return flags

    monkeypatch.setattr(arch, "clear_rays", occlude_after_change)
    change, info = arch.propose(H, rows, beta, views)
    assert not change.any()
    assert info["reason"] == "visibility"


def test_height_pairs_cannot_be_substituted_by_neighboring_ear_or_jaw_contacts():
    rows, beta, views = arches([0.]*3)
    for row, view in zip(rows, views):
        for key, shift in ((127, -8.), (356, 8.), (132, -8.), (361, 8.)):
            row["weights"][key] = 1.
            row["xy"][key][0] += shift
            view["used_ids"].append(key)
    assert not arch.propose(H, rows, beta, views)[0].any()


def test_a_large_burst_cannot_outvote_a_contradictory_capture():
    rows, beta, views = arches([.14]*5+[-.13], (0, 1, -1, 0, 2, 0),
                              groups=["A"]*5+["B"])
    change, info = arch.propose(H, rows, beta, views)
    assert not change.any()
    assert info["groups"] == 2


def test_narrowing_past_ear_without_a_real_profile_must_abstain():
    d,info=arch.propose(H,*arches([-.13]*3,(0,6,-4)))
    assert not d.any()
    assert info["reason"] in ("weak_support","little_signal","visibility")


def test_band_boundaries_alone_cannot_vote_for_a_true_silhouette():
    # At these yaw angles every near-side upper contact is a cut edge of
    # the anterior band. Three copies of that view are still one-sided.
    rows,beta,views=arches([.13]*3,(3.,5.,7.))
    delta,report=arch.propose(H,rows,beta,views)
    assert not delta.any(), report
    assert report["reason"] in ("weak_support","inconsistent","visibility")

