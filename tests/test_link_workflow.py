"""The 0.4 pass branches from a frozen 0.3 fit, including after interruption."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from portrait_fit import cli, manual, soft, store, workflow
from portrait_fit.head import load_head
from test_detail import fixture
from test_session import fake_scene, no_scene
from test_workflow import forbidden, invoke, project, ready


def _actions(head, rows, result):
    """Known, distinct deltas exercise the real codec and fixed archive axis order."""
    from portrait_fit import linkage
    reports = []
    for view in result["views"]:
        active = view["index"] == 0
        if active:
            fields = {}
            for j, region in enumerate(("eyes", "fold", "cheek", "mouth")):
                fields[region] = np.zeros_like(head.V)
                fields[region][2500 + j, 1] = (j + 1) * .001
            view["linkage"] = linkage.pack(head, fields)
        reports.append(dict(index=view["index"], regions={name: dict(applied=active)
                                                          for name in linkage.REGIONS}))
    result["linkage"] = dict(schema="linkage-1", applied=True, views=reports)
    return result


@pytest.fixture
def portrait(tmp_path, monkeypatch):
    from portrait_fit import likeness, link_review, linkage, review, tissue_review
    monkeypatch.setattr(linkage, "apply", _actions)
    for module in (likeness, link_review, review, tissue_review):
        monkeypatch.setattr(module, "render", lambda *a, **kw: b"preview")
    head = load_head()
    rows, beta, views = fixture(head, np.zeros_like(head.L), (0, -16))
    for i, row in enumerate(rows):
        photo = tmp_path/f"input-{i}.jpg"
        photo.write_bytes(bytes([i]))
        row.update(path=str(photo), sha256=store.digest(photo), reason="", option={})
    result = dict(converged=True, method="joint", beta=beta.tolist(), views=views,
                  base_views=deepcopy(views), diagnostics={}, skipped=[], selection={})
    monkeypatch.setattr(workflow, "choose", lambda *a, **kw: deepcopy(result))
    return tmp_path/"head", rows, head


def test_expression_routes_without_detection_and_v03_is_explicit(project, monkeypatch, capsys):
    base = ready(project)
    new = ready(project)
    upgrade = Mock(return_value=new)
    monkeypatch.setattr(cli, "_observe", forbidden)
    monkeypatch.setattr(workflow, "expression", upgrade)
    args = ["expression", "--project", project, "--blender", sys.executable]
    result = invoke(capsys, *args, "--version", base.name, "--timeout", 24, "--resolution", 960)
    upgrade.assert_called_once_with(project, Path(sys.executable), version=base.name, timeout=24., resolution=960)
    assert result["version"] == new.name and "未改变" in result["message"]
    invoke(capsys, *args)
    assert upgrade.call_args.kwargs == dict(version=None, timeout=180., resolution=None)
    monkeypatch.setattr(cli, "_observe", lambda *_: [dict(status="ok")])
    for verb, operation in (("new", "build"), ("revise", "revise")):
        action = Mock(return_value=new)
        monkeypatch.setattr(workflow, operation, action)
        root = project.parent/"new" if verb == "new" else project
        cmd = [verb, "--project", root, "--photos", "mock.jpg", "--blender", sys.executable]
        invoke(capsys, *cmd)
        assert "v03" not in action.call_args.kwargs
        invoke(capsys, *cmd, "--v03")
        assert action.call_args.kwargs["v03"] is True


@pytest.mark.parametrize("flags", ["expression --photos x", "expression --only lips", "expression --v03",
                                   "expression --v02", "expression --classic", "tissue --v03", "review --v03",
                                   "new --photos x --v03 --v02", "revise --photos x --classic --v03"])
def test_no_ambiguous_modes(flags):
    with pytest.raises(cli.UsageError):
        cli._parse([*flags.split(), "--project", "P"])


def test_upgrade_preserves_entire_parent_and_reports_without_runtime(portrait, monkeypatch, capsys):
    root, rows, head = portrait
    base = workflow.build(root, rows, None, v03=True, resolution=704, credit="A", scene_fn=fake_scene)
    old = store.load(base/"solution.json")
    assert "linkage" not in old and "tissue" in old
    frozen = {p: store.digest(p) for p in base.rglob("*") if p.is_file()}
    for module, name in ((workflow, "choose"), (workflow, "brows"), (soft, "compute"), (soft, "pose")):
        monkeypatch.setattr(module, name, forbidden)
    scene = Mock(side_effect=fake_scene)
    candidate = workflow.expression(root, None, scene_fn=scene)
    sol = store.load(candidate/"solution.json")
    run = store.load(candidate/"run.json")
    assert run["operation"] == "expression" and run["parent"] == base.name and run["credit"] == "A"
    assert scene.call_args.kwargs["resolution"] == 704 and scene.call_args.kwargs["fixed_brows"]
    assert run["linkage_schema"] == sol.pop("linkage")["schema"] == "linkage-1"
    for view in sol["views"]:
        view.pop("linkage", None)
    assert sol == old
    assert store.version(root) == base and not store.state(root)["adopted"]
    assert not list((root/"checks").iterdir())
    assert all(store.digest(p) == digest for p, digest in frozen.items())
    workflow._load_beta(candidate, head)
    with np.load(base/"fit.npz") as before, np.load(candidate/"fit.npz") as after:
        assert set(after.files) == set(before.files) | {"linkage_cm"}
        fields = after["linkage_cm"]
        assert fields.shape == (len(rows), 4, len(head.V), 3)
        assert not fields[1].any()
        for j in range(4):
            assert fields[0, j, 2500+j, 1] == (j+1)*.001
        for key in before.files:
            np.testing.assert_array_equal(before[key], after[key])
    with pytest.raises(ValueError, match="重复"):
        workflow.expression(root, None, version=candidate.name, scene_fn=fake_scene)
    assert len(list((root/"versions").iterdir())) == 2
    monkeypatch.setattr(cli, "_runtime", forbidden)
    page = str(candidate/"review/linkage.html")
    assert "review/linkage.html" in run["hashes"]
    assert invoke(capsys, "review", "--project", root, "--version", candidate.name)["linkage_review"] == page
    assert "linkage_review" not in invoke(capsys, "review", "--project", root)
    assert invoke(capsys, "status", "--project", root)["linkage_reviews"] == {candidate.name: page}
    store.select(root, candidate.name, action="adopt")
    assert invoke(capsys, "status", "--project", root)["linkage_review"] == page
    store.select(root, base.name, action="rollback")
    assert store.version(root) == base


@pytest.mark.parametrize("stage", ["observed", "fit"])
def test_interrupted_upgrade_never_stacks_or_refits(portrait, monkeypatch, stage):
    from portrait_fit import linkage
    root, rows, _ = portrait
    base = workflow.build(root, rows, None, v03=True, scene_fn=fake_scene)
    monkeypatch.setattr(workflow, "choose", forbidden)
    monkeypatch.setattr(workflow, "brows", forbidden)
    original = linkage.apply
    if stage == "observed":
        monkeypatch.setattr(linkage, "apply", Mock(side_effect=RuntimeError("interruption")))
    with pytest.raises(RuntimeError, match="interruption"):
        workflow.expression(root, None, scene_fn=no_scene)
    broken = root/"versions/v002"
    assert store.load(broken/"run.json")["stage"] == stage and store.version(root) == base
    monkeypatch.setattr(linkage, "apply", original if stage == "observed" else forbidden)
    saved = {p: store.digest(p) for p in broken.rglob("*") if p.is_file()}
    new = workflow.resume(root, broken.name, None, scene_fn=fake_scene)
    assert new.name == "v003" and store.version(root) == base
    assert all(store.digest(p) == value for p, value in saved.items())
    assert store.load(new/"run.json")["operation"] == "expression"
    if stage == "fit":
        assert store.load(broken/"solution.json") == store.load(new/"solution.json")


def test_new_revise_capture_and_only_keep_the_right_layers(portrait, tmp_path, monkeypatch):
    from portrait_fit import linkage
    root, rows, h = portrait
    default = workflow.build(root, rows, None, scene_fn=fake_scene)
    assert "linkage" in store.load(default/"solution.json")
    check = workflow.check
    monkeypatch.setattr(workflow, "check", lambda *a, **k: Path("precheck"))
    for legacy in (False, True):
        new = workflow.revise(root, rows, None, scene_fn=fake_scene, v03=legacy)
        sol = store.load(new/"solution.json")
        assert ("linkage" in sol) != legacy and "tissue" in sol
        assert store.version(root) == default
    selected = workflow.refine(root, None, only=["eyes"], scene_fn=fake_scene)
    sol = store.load(selected/"solution.json")
    assert not {"linkage", "tissue"}.intersection(sol)
    assert all("linkage" not in v for v in sol["views"])
    with pytest.raises(ValueError, match="0.3"):
        workflow.expression(root, None, version=selected.name, scene_fn=fake_scene)
    upgraded = workflow.tissue(root, None, version=selected.name, scene_fn=fake_scene)
    assert "linkage" not in store.load(upgraded/"solution.json")
    edited = tmp_path/"work.blend"
    edited.write_bytes(b"manual")
    move = np.zeros_like(h.V)
    move[2500, 0] = .004
    monkeypatch.setattr(manual, "extract", lambda *a, **kw: (move, np.zeros(len(h.dV))))
    after_edit = Mock(wraps=linkage.after_edit)
    monkeypatch.setattr(linkage, "after_edit", after_edit)
    new = manual.capture(root, edited, None, scene_fn=fake_scene)
    after_edit.assert_called_once()
    assert store.load(new/"solution.json")["method"] == "manual"
    with pytest.raises(ValueError, match="手改"):
        workflow.expression(root, None, version=new.name, scene_fn=fake_scene)
    writer = _score_module(monkeypatch, rows)
    monkeypatch.setattr(workflow, "align", lambda *a, **kw: [])
    report = check(root, rows, version=new.name)
    writer.assert_not_called()
    assert "expression_metrics" not in store.load(report/"result.json")


def test_archived_region_mismatch_and_missing_metadata_rejected(portrait):
    root, rows, h = portrait
    folder = workflow.build(root, rows, None, scene_fn=fake_scene)
    packed = folder/"fit.npz"
    with np.load(packed, allow_pickle=False) as data:
        before = dict(data)
    fields = before.pop("linkage_cm")
    bad = fields.copy()
    bad[0, 0, 0, 0] += .01
    for extra in ({}, {"linkage_cm": fields[:, :3]}, {"linkage_cm": bad},
                  {"linkage_cm": fields[::-1]}, {"linkage_cm": fields[:, ::-1]}):
        np.savez_compressed(packed, **before, **extra)
        with pytest.raises(ValueError, match="模型参数"):
            workflow._load_beta(folder, h)
    np.savez_compressed(packed, **before, linkage_cm=fields)
    sol = store.load(folder/"solution.json")
    sol["linkage"]["views"].reverse()
    store.save(folder/"solution.json", sol)
    with pytest.raises(ValueError, match="联动"):
        workflow._load_beta(folder, h)
    del sol["linkage"]
    store.save(folder/"solution.json", sol)
    with pytest.raises(ValueError, match="模型参数"):
        workflow._load_beta(folder, h)


def _score_module(monkeypatch, rows):
    """Only the specialist scorer and camera alignment are external to these tests."""
    import portrait_fit
    from portrait_fit import pair

    def write(folder, head, result, checked, kinds, *, guide, credit):
        assert (folder/"metrics.json").is_file() and (folder.parent/"alignment.json").is_file()
        assert not (folder.parent/"result.json").exists()
        store.save(folder/"expression-metrics.json", {"checked": len(checked)})
        (folder/"linkage.html").write_text("separate comparison", encoding="utf8")

    writer = Mock(side_effect=write)
    monkeypatch.setattr(portrait_fit, "link_score", SimpleNamespace(write=writer), raising=False)
    monkeypatch.setattr(pair, "render", lambda *a, **kw: b"preview")
    monkeypatch.setattr(cli, "_runtime", lambda _: (None, None))
    monkeypatch.setattr(cli, "_restart", lambda *_: None)
    monkeypatch.setattr(cli, "_active_lab", lambda _: True)
    monkeypatch.setattr(cli, "_observe", lambda *_: deepcopy(rows))
    return writer


def test_check_and_compare_score_only_linked_target_and_verify_both_files(portrait, monkeypatch, capsys):
    root, rows, h = portrait
    guide = dict(V=h.V[:3].copy(), F=np.array([[0, 1, 2]]), views=2)
    monkeypatch.setattr(workflow, "brows", lambda *a, **kw: guide)
    old = workflow.build(root, rows, None, v03=True, scene_fn=fake_scene)
    target = workflow.expression(root, None, scene_fn=fake_scene)
    saved = store.load(target/"solution.json")
    writer = _score_module(monkeypatch, rows)
    valid = deepcopy(saved["base_views"])
    for view in valid:
        view["used_ids"] = h.ids[np.isin(h.roles, workflow.ALIGN_ROLES)].tolist()
    monkeypatch.setattr(workflow, "align", lambda *a, **kw: deepcopy(valid))
    frozen = {p: store.digest(p) for p in root.rglob("*") if p.is_file()}
    common = ["--project", root, "--photos", "x", "--credit", "test"]
    legacy = invoke(capsys, "compare", *common, "--version", old.name, "--against", target.name)
    writer.assert_not_called()
    assert "expression_metrics" not in legacy and "linkage_review" not in legacy
    assert legacy["expression_status"] == "not_requested"
    for verb, args in (("check", []), ("compare", ["--against", old.name])):
        result = invoke(capsys, verb, *common, "--version", target.name, *args)
        check = Path(result["check_dir"])
        folder = check/"review"
        summary = store.load(check/"result.json")
        assert result["valid_views"] == summary["compared"] == len(valid)
        assert summary["paired_views"] == (len(valid) if args else 0)
        assert summary["metrics"] == store.digest(folder/"metrics.json")
        path, head, fit, observed, kinds = writer.call_args.args
        assert path == folder and fit == saved and observed == rows
        np.testing.assert_array_equal(head.V, h.V)
        assert kinds == [r["kind"] for r in store.load(check/"freeze.json")["sources"]]
        assert writer.call_args.kwargs["credit"] == "test"
        for key, value in guide.items():
            np.testing.assert_array_equal(writer.call_args.kwargs["guide"][key], value)
        for key, filename in (("expression_metrics", "expression-metrics.json"),
                              ("linkage_review", "linkage.html")):
            page = folder/filename
            assert Path(result[key]) == page and summary[key] == store.digest(page)
            original = page.read_bytes()
            page.write_bytes(b"changed")
            untrusted = cli._summary(check, scene=False)
            assert not {"linkage_review", "expression_metrics"}.intersection(untrusted)
            assert untrusted["valid_views"] == len(valid)
            assert untrusted["expression_status"] == "unverified"
            page.write_bytes(original)
    assert writer.call_count == 2
    assert all(store.digest(p) == value for p, value in frozen.items())


def test_resume_check_after_failed_score_without_views_or_brow_archive(portrait, monkeypatch, capsys):
    root, rows, _ = portrait
    monkeypatch.setattr(workflow, "brows", lambda *a, **kw: None)
    target = workflow.build(root, rows, None, scene_fn=fake_scene)
    # A loose file in the version must never be treated as an archived guide.
    (target/"scene-data/brows.npz").write_bytes(b"not in this run")
    writer = _score_module(monkeypatch, rows)
    monkeypatch.setattr(workflow, "align", lambda *a, **kw: [])
    write = writer.side_effect
    writer.side_effect = RuntimeError("score interruption")
    with pytest.raises(RuntimeError, match="score interruption"):
        workflow.check(root, rows)
    folder, = (root/"checks").glob("c*")
    assert not (folder/"result.json").exists()
    snapshot = store.digest(folder/"freeze.json")
    writer.side_effect = write
    monkeypatch.setattr(cli, "_observe", forbidden)
    out = invoke(capsys, "resume-check", "--project", root, "--check-id", folder.name)
    assert writer.call_count == 2 and writer.call_args.kwargs["guide"] is None
    assert store.digest(folder/"freeze.json") == snapshot and store.version(root) == target
    assert out["valid_views"] == out["fresh_views"] == 0
    assert out["expression_status"] == "verified"
    assert Path(out["linkage_review"]) == folder/"review/linkage.html"
    assert Path(out["expression_metrics"]) == folder/"review/expression-metrics.json"
    Path(out["expression_metrics"]).rename(folder/"review/missing.json")
    assert "linkage_review" not in cli._summary(folder, scene=False)


def test_score_code_is_part_of_the_checkpoint_signature(monkeypatch):
    original = workflow._solver_signature()
    read = Path.read_text

    def changed(path, *args, **kwargs):
        if path.name == "link_score.py":
            return "# different evaluation implementation"
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", changed)
    assert workflow._solver_signature() != original
