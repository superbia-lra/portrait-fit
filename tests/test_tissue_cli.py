"""0.3 command routing and anonymous feedback using synthetic records only."""
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

from portrait_fit import cli, store, workflow
from test_workflow import forbidden, invoke, project


def record(root, *, applied=True, legacy=False):
    folder = store.begin(root)
    proof = dict(ok=True, run_id=store.load(folder / "run.json")["run_id"], local_controls=["nose"])
    views = [dict(index=i, reference_ok=i != 1) for i in range(3)]
    metrics = dict(count=3, views=views, skipped=[], coverage={},
                   likeness=dict(applied=["nose"], regions={"nose": dict(reason="accepted")}, gaze_views=2))
    fit = dict(method="joint", views=[dict(index=i) for i in range(3)])
    if not legacy:
        proof.update(volume_controls=["malar", "buccal"], tissue_controls=["malar"] if applied else [],
                     motion_snapshots=1)
        metrics["tissue"] = dict(applied=applied, views=3, reference_views=2, motion_views=1, regions={
            "malar": dict(reason="accepted" if applied else "weak_support", views=3, groups=2,
                          peak_mm=.4 if applied else 0., private="PRIVATE"),
            "buccal": dict(reason="weak_support", views=1, groups=1, peak_mm=0.)})
        fit["views"][0]["motion"] = dict(offsets=[[.01, 0., 0.]])
        fit["views"][2]["motion"] = dict(offsets=[[0., 0., 0.]])
    store.save(folder / "solution.json", fit)
    store.save(folder / "reopen.json", proof)
    rows = []
    for i in range(3):
        photo = root / f"PRIVATE-{i}.jpg"
        if not photo.exists():
            photo.write_bytes(bytes([i]))
        rows.append({"path": photo.name, "sha256": store.digest(photo)})
    store.save(folder / "observations.json", rows)
    store.save(folder / "review/metrics.json", metrics)
    for name in ["head.blend", "fit.npz", "review/index.html", "review/likeness.html"]:
        (folder / name).write_bytes(b"fixture")
    if not legacy:
        (folder / "review/tissue.html").write_bytes(b"fixture")
    store.checkpoint(folder, "review", [p.relative_to(folder) for p in folder.rglob("*")
                                       if p.is_file() and p.name != "run.json"])
    store.finish(folder, recommend=folder.name == "v001")
    return folder


def test_tissue_is_a_scene_command_without_new_observations(project, monkeypatch, capsys):
    old = record(project, legacy=True)
    new = record(project)
    monkeypatch.setattr(cli, "_observe", forbidden)
    action = Mock(return_value=new)
    monkeypatch.setattr(workflow, "tissue", action)
    base = ["tissue", "--project", project, "--blender", sys.executable]
    result = invoke(capsys, *base, "--version", old.name, "--timeout", 20, "--resolution", 900)
    action.assert_called_once_with(project, Path(sys.executable), version=old.name, timeout=20., resolution=900)
    assert result["version"] == new.name and "未改变" in result["message"]
    assert Path(result["tissue_review"]) == new / "review/tissue.html"
    assert result["tissue_regions"] == ["malar"] and result["motion_views"] == 1
    assert result["refined_regions"] == ["nose"] and "PRIVATE" not in str(result)
    invoke(capsys, *base)
    assert action.call_args.kwargs == dict(version=None, timeout=180., resolution=None)
    assert store.version(project) == old and store.state(project)["adopted"] is None


@pytest.mark.parametrize("verb, name", [("new", "build"), ("revise", "revise"), ("refine", "refine")])
def test_modes_only_pass_explicit_overrides(verb, name, project, monkeypatch, capsys):
    action = Mock(return_value=record(project, legacy=True))
    monkeypatch.setattr(workflow, name, action)
    monkeypatch.setattr(cli, "_observe", lambda *_: [dict(status="ok")])
    root = project.parent / "new" if verb == "new" else project
    base = [verb, "--project", root, "--blender", sys.executable]
    if verb != "refine":
        base += ["--photos", "input.jpg"]
    for flags, expected in [([], {}), (["--v02"], {"v02": True}),
                            ((["--only", "nose"], {"only": ["nose"]}) if verb == "refine"
                             else (["--classic"], {"classic": True}))]:
        invoke(capsys, *base, *flags)
        assert {k: v for k, v in action.call_args.kwargs.items()
                if k in ("classic", "v02", "only") and v is not None} == expected
    invoke(capsys, *base, "--classic", "--v02", ok=False)
    assert action.call_count == 3


@pytest.mark.parametrize("args", ["tissue --photos input.jpg", "tissue --v02", "tissue --classic",
                                  "tissue --only eyes", "tissue --timeout nan", "tissue --resolution 1",
                                  "new --photos A --v02 --v02", "check --photos A --v02", "review --v02"])
def test_invalid_tissue_arguments(args):
    with pytest.raises(cli.UsageError):
        cli._parse([*args.split(), "--project", "P"])


def vote(**overrides):
    return dict({"id": "P01", "mode": "snapshot", "A": "0.3", "B": "0.2",
                 "choice": "A", "selected": "0.3"}, **overrides)


def ballot(*votes):
    return {"context": "tissue_fit_photo_review", "votes": list(votes)}


def test_review_preserves_legacy_evidence_and_separates_votes(project, tmp_path, monkeypatch, capsys):
    old = record(project, legacy=True)
    new = record(project)
    before = {p: store.digest(p) for p in project.rglob("*") if p.is_file()}
    monkeypatch.setattr(cli, "_runtime", forbidden)
    file = tmp_path / "votes.json"
    store.save(file, ballot(vote(), vote(mode="neutral", choice="B", selected="0.2"),
                            vote(id="P03", A="0.2", B="0.3", choice="same", selected=None),
                            vote(id="P03", A="0.2", B="0.3", mode="neutral", choice="neither", selected=None)))
    base = ["review", "--project", project, "--feedback", file]
    result = invoke(capsys, *base, "--version", new.name)
    assert result["local_controls"] == ["nose"] and result["regions"]["nose"]["reason"] == "accepted"
    assert result["tissue_controls"] == ["malar"] and result["volume_controls"] == ["malar", "buccal"]
    assert result["motion_snapshots"] == result["motion_views"] == 1
    assert result["tissue"]["applied_count"] == 1 and result["tissue"]["reference_views"] == 2
    assert result["tissue"]["regions"]["buccal"]["reason"] == "weak_support"
    assert result["tissue"]["regions"]["malar"]["peak_mm"] == .4
    assert "PRIVATE" not in str(result)
    feedback = result["feedback"]
    assert feedback["context"] == "tissue_fit_photo_review" and feedback["version_verified"] is False
    assert feedback["choices"] == {
        "snapshot": {"0.2": [], "0.3": ["P01"], "same": ["P03"], "neither": []},
        "neutral": {"0.2": ["P01"], "0.3": [], "same": [], "neither": ["P03"]}}
    invoke(capsys, *base, ok=False)
    invoke(capsys, *base, "--version", old.name, ok=False)
    assert before == {p: store.digest(p) for p in project.rglob("*") if p.is_file()}


def test_ballot_requires_a_reference_and_a_real_change(project, tmp_path, capsys):
    folder = record(project, applied=False)
    file = tmp_path / "votes.json"
    args = ["review", "--project", project, "--version", folder.name, "--feedback", file]
    store.save(file, ballot(vote()))
    result = invoke(capsys, *args)
    assert not result["tissue_regions"] and not result["tissue"]["applied_count"]
    assert result["feedback"]["choices"]["snapshot"]["0.3"] == ["P01"]
    for bad in (vote(mode="neutral"), vote(id="P02"), vote(id="P03")):
        store.save(file, ballot(bad))
        invoke(capsys, *args, ok=False)


def test_malformed_tissue_feedback_is_refused_without_echo(project, tmp_path, capsys):
    folder = record(project)
    file = tmp_path / "votes.json"
    args = ["review", "--project", project, "--version", folder.name, "--feedback", file]
    for wrong in (ballot(), ballot(vote(), vote()), ballot(vote(id="P02")), ballot(vote(id="P09")),
                  ballot(vote(mode="motion")), ballot(vote(mode="fixed")), ballot(vote(choice="same")),
                  ballot(vote(A="0.2")), ballot(vote(selected="0.2")), ballot(vote(comment="PRIVATE")),
                  ballot(vote(), vote(mode="neutral", A="0.2", B="0.3", selected="0.2")),
                  dict(ballot(vote()), reviewer="PRIVATE"), dict(ballot(vote()), context="fit_photo_review")):
        store.save(file, wrong)
        assert "PRIVATE" not in str(invoke(capsys, *args, ok=False))
    raw = json.dumps(ballot(vote()))
    for text in (raw.replace('"id":', '"id":"P03","id":'), raw + " " * 262144):
        file.write_text(text, encoding="utf8")
        invoke(capsys, *args, ok=False)


def test_known_tissue_errors_never_include_user_paths():
    for message in ("当前版本已有软组织层，请勿重复叠加", "请从联合拟合的精修版本添加软组织层",
                    "软组织分区损坏或与当前底模不兼容"):
        assert cli._error(ValueError(message + "。PRIVATE")) == {"message": message}


@pytest.mark.parametrize("mode", ["snapshot", "neutral"])
@pytest.mark.parametrize("changed", [False, True])
def test_tissue_never_counts_changed_or_missing_photo(project, tmp_path, capsys, mode, changed):
    folder = record(project)
    photo = project / "PRIVATE-0.jpg"
    args = ["review", "--project", project, "--version", folder.name]
    file = tmp_path / "votes.json"
    store.save(file, ballot(vote(mode=mode)))
    invoke(capsys, *args, "--feedback", file)
    if changed:
        photo.write_bytes(b"replacement")
    else:
        photo.unlink()
    report = invoke(capsys, *args)
    assert report["reference_check"]["changed" if changed else "missing"] == ["P01"]
    error = invoke(capsys, *args, "--feedback", file, ok=False)
    assert "PRIVATE" not in str(error)
    store.save(file, ballot(vote(id="P03", mode=mode)))
    invoke(capsys, *args, "--feedback", file)
