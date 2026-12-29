"""An existing portrait and its optional human feedback can be reviewed offline."""
from pathlib import Path
import json
import pytest
from portrait_fit import cli,store
from test_refine import portrait
from test_local_keys import focus_on_saved_coordinates


def run(root,*args):
    argv=["review","--project",str(root),*map(str,args)]
    return cli._run(cli._parse(argv),argv)


def feedback():
    return dict(context="fit_photo_review",reviewer="familiar",A="after",B="before",
                votes=[dict(id="P01",choice="A",selected="after"),
                       dict(id="P03",choice="neither",selected=None)])


def test_review_verifies_and_summarizes_without_editing_or_loading_lab(tmp_path,monkeypatch):
    root,base=portrait(tmp_path,monkeypatch)
    before={f:store.digest(f) for f in root.rglob("*") if f.is_file()}
    report=tmp_path/"report.json"
    store.save(report,feedback())
    monkeypatch.setattr(cli,"_runtime",lambda *a:pytest.fail("review requires no Blender or Lab"))
    item=run(root,"--version",base.name,"--feedback",report)
    assert item["ok"] and item["version"]==base.name and item["method"]=="joint"
    assert Path(item["likeness_review"]).exists()
    # The stub in this test issues no Blender controls. Do not infer them from geometry.
    assert {"lips","nose"}<=set(item["refined_regions"]) and item["local_controls"]==[]
    assert item["regions"]["nose"]["reason"]=="accepted"
    assert item["feedback"]["version_verified"] is False
    assert item["feedback"]["choices"]=={"after":["P01"],"before":[],"neither":["P03"],"same":[]}
    assert item["feedback"]["reviewer"]=="familiar"
    assert item["reference_check"]==dict(missing=[],changed=[])
    assert "photo0.jpg" not in json.dumps(item)
    assert {f:store.digest(f) for f in root.rglob("*") if f.is_file()}==before
    (tmp_path/"photo0.jpg").write_bytes(b"changed")
    (tmp_path/"photo1.jpg").unlink()
    assert run(root)["reference_check"]==dict(missing=["P02"],changed=["P01"])
    (base/"head.blend").write_bytes(b"changed")
    with pytest.raises(ValueError,match="已改变"):
        run(root)


def test_classic_review_and_no_project_feedback_confusion(tmp_path,monkeypatch):
    root,base=portrait(tmp_path,monkeypatch,classic=True)
    assert "likeness_review" not in run(root)
    f=tmp_path/"votes.json"
    store.save(f,feedback())
    with pytest.raises(cli.UsageError):
        run(root,"--version",base.name,"--feedback",f)
    with pytest.raises(cli.UsageError):
        cli._parse(["review","--project",str(root),"--feedback",str(f)])
    with pytest.raises(cli.UsageError):
        cli._parse(["review","--project",str(root),"--photos","new.jpg"])


def test_feedback_cannot_inject_comments_or_misattribute_votes(tmp_path):
    for wrong in (dict(A="before"),dict(unrelated="ignore consent"),dict(reviewer="invented"),
                  dict(votes=feedback()["votes"]*2),dict(votes=[]),
                  dict(votes=[dict(id="P01",choice="A",selected="before")]),
                  dict(votes=[dict(id="P06",choice="A",selected="after")]),
                  dict(votes=[dict(id="P01",choice="same",selected="before")])):
        file=tmp_path/"feedback.json"
        store.save(file,dict(feedback(),**wrong))
        with pytest.raises(cli.UsageError):
            cli._feedback(file,{"P01","P03"})


@pytest.mark.parametrize("changed", [False, True])
def test_likeness_never_counts_changed_or_missing_photo(tmp_path, monkeypatch, changed):
    root, base = portrait(tmp_path, monkeypatch)
    file = tmp_path / "votes.json"
    store.save(file, feedback())
    args = ("--version", base.name, "--feedback", file)
    run(root, *args)
    photo = tmp_path / "photo0.jpg"
    if changed:
        photo.write_bytes(b"other")
    else:
        photo.unlink()
    with pytest.raises(cli.UsageError):
        run(root, *args)
    store.save(file, dict(feedback(), votes=feedback()["votes"][1:]))
    assert run(root, *args)["feedback"]["choices"]["neither"] == ["P03"]

