"""Verify local fit ballots against a disposable, registered version."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from portrait_fit import cli, detail, link_review, soft, store
from test_link_review import case
from test_workflow import invoke


def _project(tmp_path, monkeypatch, *, heldout=False, register_images=True, swap_images=False):
    args = case(tmp_path)
    root = tmp_path / "head"
    store.initialize(root)
    folder = store.begin(root)
    args["folder"] = folder / "review"
    h, fit, row = args["head"], args["result"], args["rows"][0]
    fit["detail"] = dict(schema=detail._VERSION, topology=h.fingerprint, indices=[], offsets=[])
    fit["tissue"] = dict(schema="tissue-1", topology=h.fingerprint, applied=False, parts={},
                         regions={r: dict(peak_mm=0.) for r in soft.ZONES})
    fit["linkage"]["profile"] = {"PRIVATE": "not for the summary"}
    for i in (2, 3, 4, 5):
        view = deepcopy(fit["views"][0])
        view["index"] = i
        part = view["linkage"]["parts"]["mouth"]
        if i == 3:
            del view["linkage"]
        else:
            if i == 5:
                part["indices"] = [400]  # Outside the stand-in renderer's visible area.
            view["linkage"]["parts"] = {"mouth": part}
        fit["views"].append(view)
        fit["linkage"]["views"].append(dict(index=i, prior_used=False, regions={
            k: dict(applied=i != 3 and k == "mouth") for k in link_review.FOCUS}))
    args["rows"] = [row, {}, row, row, dict(row, sha256="wrong"), row]
    monkeypatch.setattr(link_review, "render", lambda head, *a, **kw: head.V[[44, 474, 892, 1560]].tobytes())
    link_review.write(**args, heldout=heldout)
    if swap_images:
        page = folder / "review/linkage.html"
        text = page.read_text(encoding="utf8")
        raw = text.split('id="dataset">', 1)[1].split("</script>", 1)[0]
        first, second = json.loads(raw)["cards"][:2]
        page.write_text(text.replace(first["snapshot"][1], second["snapshot"][1]), encoding="utf8")
    views = [dict(index=v["index"], reference_ok=v["index"] != 4) for v in fit["views"]]
    store.save(folder / "review/metrics.json", dict(views=views, count=6, coverage={}, skipped=[],
                                                  method="manual", credit="PRIVATE"))
    store.save(folder / "solution.json", fit)
    store.save(folder / "observations.json", args["rows"])
    store.save(folder / "scene-data/scene.json", {})
    store.save(folder / "reopen.json", dict(ok=True, run_id=store.load(folder / "run.json")["run_id"],
                                           linkage_snapshots=4, linkage_reset_roundtrip=True,
                                           linkage_controls=[*link_review.FOCUS, "PRIVATE"]))
    for path in ("head.blend", "fit.npz", "review/index.html"):
        (folder / path).write_bytes(b"fixture")
    files = [f.relative_to(folder) for f in folder.rglob("*") if f.is_file() and f.name != "run.json"
             and (register_images or f.suffix != ".png")]
    store.checkpoint(folder, "review", files, method="manual", linkage_schema="linkage-1",
                     tissue_schema="tissue-1")
    store.finish(folder, recommend=True)
    return root, folder, Path(row["path"])


def vote(**options):
    return dict({"id": "P01", "mode": "spirit", "A": "original", "B": "linked",
                 "choice": "B", "selected": "linked"}, **options)


def ballot(*votes):
    return {"context": "linkage_fit_photo_review", "votes": list(votes)}


def test_dual_ballot_summary_readonly_without_scientific_runtime(tmp_path, monkeypatch):
    root, folder, photo = _project(tmp_path, monkeypatch)
    before = {p: store.digest(p) for p in root.rglob("*") if p.is_file()}
    feedback = tmp_path / "answers.json"
    store.save(feedback, ballot(vote(), vote(mode="shape", choice="A", selected="original"),
                                vote(id="P03", A="linked", B="original", choice="same", selected=None),
                                vote(id="P03", A="linked", B="original", mode="shape",
                                     choice="neither", selected=None)))
    job = subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", str(cli.ENTRY), "review",
                          "--project", str(root), "--version", folder.name, "--feedback", str(feedback)],
                         capture_output=True, encoding="utf8", timeout=30)
    assert job.returncode == 0, (job.stdout, job.stderr)
    result = json.loads(job.stdout)
    assert "PRIVATE" not in job.stdout and photo.name not in job.stdout
    summary = result["linkage"]
    assert summary["views"] == 5 and summary["changed_views"] == 4
    assert summary["region_counts"] == dict(eyes=1, fold=1, cheek=1, mouth=4)
    assert summary["joint_edges"] == 3 and summary["joint_views"] == summary["prior_used_views"] == 1
    assert summary["reopen"] == dict(ok=True, snapshots=4, reset_roundtrip=True, controls=list(link_review.FOCUS))
    assert summary["diagnostics_scope"] == "before_manual_edit"
    report = result["feedback"]
    assert report["context"] == "linkage_fit_photo_review" and report["version_verified"] is False
    assert report["counts"]["spirit"] == dict(original=0, linked=1, neither=0, same=1)
    assert report["counts"]["shape"] == dict(original=1, linked=0, neither=1, same=0)
    assert report["choices"]["shape"]["original"] == ["P01"]
    assert report["choices"]["shape"]["neither"] == ["P03"]
    assert {p: store.digest(p) for p in root.rglob("*") if p.is_file()} == before


def test_invalid_ballots_unavailable_identical_or_stale_photo(tmp_path, monkeypatch, capsys):
    root, folder, photo = _project(tmp_path, monkeypatch)
    file = tmp_path / "ballot.json"
    cmd = ["review", "--project", root, "--version", folder.name, "--feedback", file]
    for wrong in (
        ballot(), ballot(vote(), vote()), ballot(vote(id="P02")), ballot(vote(id="P04")),
        ballot(vote(id="P05")), ballot(vote(id="P06")), ballot(vote(id="P07")),
        ballot(vote(mode="snapshot")), ballot(vote(mode="neutral")), ballot(vote(A="linked")),
        ballot(vote(B="0.3")), ballot(vote(choice="same")), ballot(vote(selected="original")),
        ballot(vote(), vote(mode="shape", A="linked", B="original", selected="original")),
        ballot(vote(comment="PRIVATE")), dict(ballot(vote()), extra="PRIVATE"),
        dict(ballot(vote()), context="tissue_fit_photo_review"),
        dict(ballot(vote()), context="fit_photo_review"),
    ):
        store.save(file, wrong)
        assert "PRIVATE" not in str(invoke(capsys, *cmd, ok=False))
    text = json.dumps(ballot(vote()))
    for raw in (text.replace('"id":', '"id":"P03","id":'), text + " " * 262144):
        file.write_text(raw, encoding="utf8")
        invoke(capsys, *cmd, ok=False)
    store.save(file, dict(ballot(vote()), context="linkage_check_photo_review"))
    assert "补照" in invoke(capsys, *cmd, ok=False)["message"]
    store.save(file, ballot(vote(mode="shape")))
    partial = invoke(capsys, *cmd)
    assert partial["feedback"]["choices"]["shape"]["linked"] == ["P01"]
    assert not any(partial["feedback"]["counts"]["spirit"].values())
    photo.write_bytes(b"changed")
    invoke(capsys, *cmd, ok=False)
    photo.unlink()
    invoke(capsys, *cmd, ok=False)


@pytest.mark.parametrize("failure", ["heldout", "unregistered", "edited_page", "edited_image", "swapped"])
def test_requires_the_registered_fit_page_and_both_verified_renders(tmp_path, monkeypatch, capsys, failure):
    root, folder, _ = _project(tmp_path, monkeypatch, heldout=failure == "heldout",
                               register_images=failure != "unregistered", swap_images=failure == "swapped")
    file = tmp_path / "ballot.json"
    store.save(file, ballot(vote()))
    if failure == "edited_page":
        (folder / "review/linkage.html").write_bytes(b"PRIVATE")
    elif failure == "edited_image":
        next((folder / "review").glob("linkage-*.png")).write_bytes(b"PRIVATE")
    result = invoke(capsys, "review", "--project", root, "--version", folder.name,
                    "--feedback", file, ok=False)
    assert "PRIVATE" not in str(result)
