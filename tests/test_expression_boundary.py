"""A failed initial fit can exclude a complete extreme lip arc, never a residual."""
from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest

from portrait_fit import lip_seam, store, workflow
from portrait_fit.head import load_head
from test_detail import fixture
from test_session import fake_scene


@pytest.fixture(scope="module")
def head():
    return load_head()


def _lips(row, gap, roll=0.):
    theta = np.deg2rad(roll)
    axes = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    xy = np.asarray(row["xy"])
    x = np.linspace(0., 1., 11)
    for line, outer, sign in ((lip_seam.UPPER, [37, 0, 267], -1.),
                              (lip_seam.LOWER, [84, 17, 314], 1.)):
        y = sign * gap * .5 * 4 * x * (1 - x)
        xy[list(line)] = [500, 620] + 135 * np.column_stack((x-.5, y)) @ axes
        rim = np.column_stack((x[3:8:2]-.5, y[3:8:2] + sign*.07))
        xy[outer] = [500, 620] + 135 * rim @ axes
    xy[[61, 291]] = [500, 620] + 135 * np.array([[-.55, 0.], [.55, 0.]]) @ axes
    row.update(xy=xy.tolist(), raw_xy=xy.tolist(), weights=np.ones(478).tolist())


@pytest.fixture
def batch(head):
    rows, beta, views = fixture(head, np.zeros_like(head.L), (0, -12, 16, 4))
    for i, (row, view, gap) in enumerate(zip(rows, views, (.13, .59, .53, .12), strict=True)):
        row.update(path=f"photo-{i}.jpg", reason="", option={})
        _lips(row, gap, roll=10 * i)
        # Deliberately identical flags. Large errors are not evidence of opening.
        view.update(used_ids=head.ids.tolist(), large_residual_ids=[61, 78, 13, 14, 308, 291])
    return rows, beta.tolist(), views


def _failure(views):
    def diagnostics(scales):
        return dict(reason="no_converged_branch", branches=[
            dict(focal_scale=f, reason="repeated_expression_boundary", converged=False) for f in scales])
    result = dict(method="failed", converged=False, beta=None, views=[], base_views=deepcopy(views),
                  skipped=[], diagnostics=diagnostics(workflow.FOCAL_SCALES))
    result["coarse"] = dict(result, method="macro8", diagnostics=diagnostics((1.4,)))
    return result


def _joint(beta, views):
    kept = deepcopy([views[0], views[3]])
    return dict(method="joint", converged=True, beta=beta, views=kept, base_views=deepcopy(kept),
                skipped=[dict(index=i, reason="extreme_opening") for i in (1, 2)],
                diagnostics=dict(reason="stable", branches=[dict(converged=True, reason="stable")]),
                selection=dict(fallback=False, reason="joint_converged"))


@pytest.mark.parametrize("roll", [-100, -24, 0, 42, 90])
def test_signed_normal_is_independent_of_roll(batch, roll):
    rows, _, views = batch
    _lips(rows[1], .53, roll)
    assert workflow._opening_ratio(rows[1], views[1]) == pytest.approx(.53)
    _lips(rows[1], .13, roll)
    assert workflow._opening_ratio(rows[1], views[1]) == pytest.approx(.13)


@pytest.mark.parametrize("case", [
    "masked_flank", "weak_corner", "hidden_anchor", "offscreen", "nonfinite", "oblique",
    "sparse", "corrected", "raw_mismatch", "one_sided", "isolated_gap", "outer_crossing",
    "short_chord", "reversed_lips", "unordered", "moderate", "lateral_error",
])
def test_incomplete_or_spurious_opening_never_excludes_a_photo(batch, head, monkeypatch, case):
    rows, _, views = batch
    row, view = rows[1], views[1]
    _lips(row, .55)
    _lips(rows[2], .16)
    if case == "masked_flank":
        row["weights"][317] = 0
    elif case == "weak_corner":
        row["weights"][78] = .01
    elif case == "hidden_anchor":
        view["used_ids"].remove(267)
    elif case == "offscreen":
        row["xy"][95][1] = -1.
    elif case == "nonfinite":
        row["xy"][178][1] = float("nan")
    elif case == "oblique":
        view["yaw"] = 48.
    elif case == "sparse":
        row["source"] = "manual_sparse"
    elif case == "corrected":
        row["option"]["corrections"] = {"13": row["xy"][13]}
    elif case == "raw_mismatch":
        row["raw_xy"][13][1] -= .2
    elif case == "one_sided":
        for upper, lower in zip(lip_seam.UPPER[6:-1], lip_seam.LOWER[6:-1]):
            row["xy"][lower][1] = row["xy"][upper][1] + 3.
    elif case == "isolated_gap":
        _lips(row, .12)
        row["xy"][14][1] += 62.
    elif case == "outer_crossing":
        row["xy"][314][1] = row["xy"][312][1]
    elif case == "short_chord":
        row["xy"] = (np.asarray(row["xy"]) * .25).tolist()
    elif case == "reversed_lips":
        _lips(row, -.55)
    elif case == "unordered":
        row["xy"][311][0] = row["xy"][82][0]
    elif case == "moderate":
        _lips(row, .41)
    elif case == "lateral_error":
        _lips(row, .13, roll=70)
        row["xy"][14][0] += 28
        row["xy"][14][1] += 80
    if case != "raw_mismatch":
        row["raw_xy"] = deepcopy(row["xy"])
    first = _failure(views)
    choose = Mock(return_value=first)
    monkeypatch.setattr(workflow, "choose", choose)
    result, original = workflow._choose_new(rows, head, 100.)
    assert result is first and original is rows
    choose.assert_called_once()


@pytest.mark.parametrize("case", ["already_joint", "macro8", "partial", "mixed", "macro_failure",
                                   "timeout", "only_one_regular", "unobserved", "no_arc"])
def test_only_a_complete_same_cause_failure_with_two_regular_views_can_retry(batch, head, monkeypatch, case):
    rows, beta, views = batch
    first = _failure(views)
    if case in ("already_joint", "macro8"):
        first = _joint(beta, views)
        first["method"] = "joint" if case == "already_joint" else "macro8"
    elif case == "partial":
        first["diagnostics"]["branches"].pop()
    elif case == "mixed":
        first["diagnostics"]["branches"][1]["reason"] = "repeated_shape_or_focal_boundary"
    elif case == "macro_failure":
        first["coarse"]["diagnostics"]["branches"][0]["reason"] = "round_budget"
    elif case == "timeout":
        first["diagnostics"]["reason"] = "time_budget"
    elif case == "only_one_regular":
        rows[3]["weights"][13] = 0
    elif case == "unobserved":
        first["base_views"] = first["base_views"][:1] + first["base_views"][3:]
    elif case == "no_arc":
        _lips(rows[1], .12)
        _lips(rows[2], .15)
    choice = Mock(return_value=first)
    monkeypatch.setattr(workflow, "choose", choice)
    result, kept = workflow._choose_new(rows, head, 60.)
    assert result is first and kept is rows
    choice.assert_called_once()


@pytest.mark.parametrize("case", ["budget_spent", "late_success", "timeout", "failed", "macro8",
                                   "bad_neutral", "bad_snapshot", "extra_view", "renumber", "coarse"])
def test_no_invalid_trial_or_time_overrun_can_replace_the_original(batch, head, monkeypatch, case):
    rows, beta, views = batch
    first = _failure(views)
    before = deepcopy(first)
    trial = _joint(beta, views)
    clock = [10., 11., 12., 13.]
    if case == "budget_spent":
        clock[2] = 15.
    elif case == "late_success":
        clock[3] = 16.
    elif case == "timeout":
        trial = TimeoutError()
    elif case == "failed":
        trial = _failure(views)
    elif case == "macro8":
        trial["method"] = "macro8"
    elif case in ("bad_neutral", "bad_snapshot"):
        outcomes = [{"bad": True}]
        if case == "bad_snapshot":
            outcomes.insert(0, {"bad": False})
        monkeypatch.setattr(type(head), "surface_issues", Mock(side_effect=outcomes))
    elif case == "extra_view":
        trial["views"].append(views[1])
    elif case == "renumber":
        trial["views"][1]["index"] = 1
    elif case == "coarse":
        trial["coarse"] = dict(views=views)
    choice = Mock(side_effect=[first, trial])
    monkeypatch.setattr(workflow, "choose", choice)
    monkeypatch.setattr(workflow, "monotonic", Mock(side_effect=clock))
    result, kept = workflow._choose_new(rows, head, 5.)
    assert kept is rows and not result["converged"] and first == before
    assert choice.call_count == (1 if case == "budget_spent" else 2)
    if choice.call_count == 2:
        assert choice.call_args.kwargs["timeout"] == 3.
        audit = result["diagnostics"]["opening_retry"]
        assert audit["initial"] == before["diagnostics"]
        assert audit["status"] == ("time_budget" if case in ("timeout", "late_success") else "rejected")


@pytest.mark.parametrize("mode", [{"classic": True}, {"v02": True}, {"v03": True},
                                  {"operation": "revise"}, {"resumed_from": "v001"}])
def test_legacy_modes_revisions_and_retries_keep_the_original_strategy(batch, head, tmp_path, monkeypatch, mode):
    rows, _, views = batch
    root = tmp_path/"project"
    store.initialize(root)
    original = _failure(views)
    strategy = Mock(return_value=original)
    monkeypatch.setattr(workflow, "choose", strategy)
    with pytest.raises(ValueError, match="收敛"):
        workflow._publish(root, rows, None, None, head=head, **mode)
    strategy.assert_called_once()
    assert store.load(root/"versions/v001/diagnostics.json") == original["diagnostics"]


def test_published_solution_keeps_original_row_numbers_and_unmodified_observations(batch, tmp_path, monkeypatch):
    from portrait_fit import detail, likeness, linkage, link_review, review, soft, tissue_review
    rows, beta, views = batch
    for i, row in enumerate(rows):
        p = tmp_path/row["path"]
        p.write_bytes(bytes([i]))
        row.update(path=str(p), sha256=store.digest(p))
    original = deepcopy(rows)
    first = _failure(views)
    trial = _joint(beta, views)
    choose = Mock(side_effect=[first, trial])
    monkeypatch.setattr(workflow, "choose", choose)
    for module in (likeness, link_review, review, tissue_review):
        monkeypatch.setattr(module, "render", lambda *a, **k: b"preview")
    observed = []

    def probe(module, name):
        fn = getattr(module, name)

        def inspect(h, working, *args, **kw):
            assert len(working) == 4
            for i in (1, 2):
                assert working[i]["status"] == "skip" and working[i]["reason"] == "extreme_opening"
                assert not {"xy", "raw_xy", "sha256", "weights"}.intersection(working[i])
            observed.append(name)
            return fn(h, working, *args, **kw)
        monkeypatch.setattr(module, name, inspect)

    probe(detail, "compute")
    probe(soft, "compute")
    probe(linkage, "apply")
    scene = Mock(side_effect=fake_scene)
    root = tmp_path/"project"
    folder = workflow.build(root, rows, None, scene_fn=scene)
    assert observed == ["compute", "compute", "apply"]
    assert rows == original == workflow._restore(root, store.load(folder/"observations.json"))
    assert choose.call_count == 2
    assert len(choose.call_args.args[0]) == 4
    assert all(choose.call_args.args[0][i]["status"] == "skip" for i in (1, 2))
    assert [v["index"] for v in scene.call_args.args[3]] == [0, 3]
    sol = store.load(folder/"solution.json")
    assert [v["index"] for v in sol["linkage"]["views"]] == [0, 3]
    assert sol["skipped"] == trial["skipped"]
    audit = sol["diagnostics"]["opening_retry"]
    assert audit["status"] == "accepted" and audit["initial"] == first["diagnostics"]
    assert audit["initial_macro"] == first["coarse"]["diagnostics"]
    assert [i["index"] for i in audit["excluded"]] == [1, 2]
    assert [i["opening_ratio"] for i in audit["excluded"]] == pytest.approx([.59, .53])
    with np.load(folder/"fit.npz", allow_pickle=False) as saved:
        assert saved["original_indices"].tolist() == [0, 3]
    metrics = store.load(folder/"review/metrics.json")
    assert [v["id"] for v in metrics["views"]] == ["P01", "P04"]
    assert [(v["id"], v["reason"]) for v in metrics["skipped"]] == [
        ("P02", "extreme_opening"), ("P03", "extreme_opening")]
    assert len(store.load(root/"inputs/manifest.json")) == 4
