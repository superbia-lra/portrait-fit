"""Interrupted version and re-measurement cases from the release review."""
import json
from types import SimpleNamespace

import pytest
from portrait_fit import cli, store, workflow
from test_session import fake_scene, no_scene, sample
from test_store import stage


def test_correction_replaces_first_observation_not_its_discarded_duplicate(tmp_path):
    _, rows = sample(tmp_path)
    a = rows[0]
    dup = dict(a, status="duplicate", reason="same_pixels_or_flip")
    changed = dict(a, option={"corrections": {"1": [81., 95.]}})
    next_rows = workflow._revision_rows([a, dup], [changed])
    assert [r for r in next_rows if r["status"] == "ok"] == [changed]
    assert next_rows[0] == changed
    assert a["option"] != changed["option"]


def test_exclusion_supersedes_prior_measurement_and_cannot_reenable_a_copy(tmp_path):
    _, rows = sample(tmp_path)
    a = rows[0]
    b = dict(a, pixel_hash="b", sha256="b")
    c = dict(a, pixel_hash="c", sha256="c")
    excluded = dict(a, status="skip", reason="no_usable_points", option={"exclude":["all"]})
    duplicate = dict(a, sha256="other bytes")
    for fresh, expected in [([excluded, c],[b,c]), ([excluded],[b]), ([excluded,duplicate],[b])]:
        nxt = workflow._revision_rows([a,duplicate,b],fresh)
        assert [r for r in nxt if r["status"] == "ok"] == expected
        assert nxt[0]["status"] == "skip"
    with pytest.raises(ValueError):
        workflow._revision_rows([a],[excluded])
    with pytest.raises(ValueError):
        workflow._revision_rows([a,b],[dict(excluded, status="error", reason="ValueError"),c])


def test_discarded_duplicate_with_new_correction_never_silently_ignored(tmp_path):
    _,rows=sample(tmp_path)
    a=rows[0]
    dup=dict(a,path="copy.jpg",sha256="different",status="duplicate",
             reason="same_pixels_or_flip",option={"corrections":{"1":[85.,92.]}})
    with pytest.raises(ValueError,match="副本"):
        workflow._revision_rows(rows,[a,dup])
    # Matching settings and unedited copies must still be accepted.
    good=dict(dup,option=a["option"])
    assert workflow._revision_rows(rows,[a,good])==[a]
    changed=dict(a,option=dup["option"])
    assert workflow._revision_rows(rows,[changed,dup])==[changed]
    removed=dict(dup,option={"exclude":["all"]})
    b=dict(a,pixel_hash="b",sha256="b")
    kept=workflow._revision_rows([a,b],[a,removed])
    assert [r for r in kept if r["status"]=="ok"]==[b]


def test_revise_may_only_drop_a_previous_source(monkeypatch,tmp_path):
    p, rows = sample(tmp_path)
    a = rows[0]
    b = dict(a, pixel_hash="b", sha256="b")
    root = tmp_path / "project"
    second = tmp_path / "b.jpg"
    second.write_bytes(b"alternate angle")
    b.update(path=str(second),sha256=store.digest(second))
    folder = workflow.build(root, [a,b], None, scene_fn=fake_scene)
    excluded = dict(a, status="skip", reason="no_usable_points", option={"exclude":["all"]})
    import portrait_fit.observe as ob
    monkeypatch.setattr(ob, "observe", lambda *a, **k: [excluded])
    request = SimpleNamespace(photos=[p], options=None, group=None, verb="revise")
    assert cli._observe(request,tmp_path)==[excluded]
    version=workflow.revise(root,[excluded],None,scene_fn=fake_scene)
    assert store.load(version/"observations.json")[0]["status"]=="skip"
    assert [v["index"] for v in store.load(version/"solution.json")["views"]] == [1]
    assert store.version(root) == folder


def test_capture_interrupted_before_fit_cannot_fall_back_to_automatic_fit(tmp_path, monkeypatch):
    _, rows = sample(tmp_path)
    root = tmp_path / "project"
    folder = workflow.build(root,rows,None,scene_fn=fake_scene)
    manual = store.load(folder / "solution.json")
    manual["method"] = "manual"
    def interrupt(*a,**kw):
        raise OSError("power loss")
    monkeypatch.setattr(workflow,"_persist_solution",interrupt)
    with pytest.raises(OSError):
        workflow._publish(root,rows,None,folder.name,old_fit=manual,scene_fn=fake_scene)
    def never(*a,**kw):
        pytest.fail("dropped edit and started ordinary fit")
    monkeypatch.setattr(workflow,"choose",never)
    with pytest.raises(ValueError,match="capture"):
        workflow.resume(root,"v002",None,scene_fn=fake_scene)
    assert not (root/"versions"/"v003").exists()
    assert store.version(root) == folder


def test_reject_resume_in_changed_python_runtime(tmp_path, monkeypatch):
    _, rows = sample(tmp_path)
    root = tmp_path / "project"
    with pytest.raises(RuntimeError):
        workflow.build(root,rows,None,scene_fn=no_scene)
    monkeypatch.setattr(workflow,"versions",lambda:{"numpy":"other"})
    with pytest.raises(ValueError,match="环境"):
        workflow.resume(root,"v001",None,scene_fn=fake_scene)


def test_resume_after_ready_marker_but_before_manifest_commit(tmp_path,monkeypatch):
    _, rows = sample(tmp_path)
    root = tmp_path / "project"
    with monkeypatch.context() as patch:
        patch.setattr(store,"_history",lambda *a,**k: (_ for _ in ()).throw(OSError("disk busy")))
        with pytest.raises(OSError):
            workflow.build(root,rows,None,scene_fn=fake_scene)
    orphan = root / "versions" / "v001"
    assert store.load(orphan / "run.json")["status"] == "ready"
    assert store.state(root)["recommended"] is None
    new = workflow.resume(root, "v001", None, scene_fn=fake_scene)
    assert new.name == "v002" and store.version(root) == new


def test_auxiliary_log_failure_cannot_reverse_a_committed_result(tmp_path,capsys):
    root=tmp_path/"project"
    store.initialize(root)
    folder=stage(root,store)
    store.finish(folder,recommend=True)
    log=root/"decisions.md"
    log.rename(root/"saved.md")
    log.mkdir()
    assert cli.main(["adopt","--project",str(root),"--version",folder.name]) == 0
    reply=json.loads(capsys.readouterr().out)
    assert reply["ok"] and "decisions.md" in reply["warning"]
    assert store.state(root)["adopted"] == folder.name
    assert store.state(root)["history"][-1]["action"]=="adopt"


def test_check_timeout_is_not_a_finished_check(tmp_path):
    _, rows=sample(tmp_path)
    root=tmp_path/"project"
    workflow.build(root,rows,None,scene_fn=fake_scene)
    with pytest.raises(TimeoutError):
        workflow.check(root,rows,timeout=1e-9)
    f=next((root/"checks").glob("c*"))
    assert (f/"freeze.json").is_file() and not (f/"result.json").exists()
    with pytest.raises(TimeoutError):
        workflow.resume_check(root,f.name)
    assert not (f/"result.json").exists()


def test_setup_rejects_blender_older_than_doctor(tmp_path,monkeypatch):
    import prepare_runtime as setup
    py=setup.venv_python(tmp_path)
    py.parent.mkdir(parents=True)
    py.touch()
    (tmp_path/"venv"/"pyvenv.cfg").touch()
    monkeypatch.setattr(setup,"ensure_model",lambda *a,**kw: None)
    monkeypatch.setattr(setup.subprocess,"run",lambda *a,**kw: SimpleNamespace(stdout="Blender 4.2.7\n"))
    with pytest.raises(ValueError,match="4.3.0"):
        setup.check(tmp_path,py)

