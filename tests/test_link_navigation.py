"""Navigation is published only for a finished sibling of the matching review."""
import json
from pathlib import Path
import re

import pytest

from portrait_fit import link_review, review
from test_link_review import case


def prepared(tmp_path, monkeypatch, *, heldout=False, reference=True):
    args = case(tmp_path)
    args.update(heldout=heldout, credit='</script><img src="unsafe">' + link_review._ENTRY)
    folder = args["folder"]
    if not reference:
        args["rows"][0]["sha256"] = "changed"
    # Keep the real main template, projectors, metrics and local reference.
    def paint(h, *a, **kw):
        return h.V[[44, 474, 892, 1560]].tobytes()

    monkeypatch.setattr(review, "render", paint)
    monkeypatch.setattr(link_review, "render", paint)
    fit = args["result"]
    review.write_review(folder, "同机位 __PORTRAIT_DATA__ " + link_review._ENTRY, args["rows"],
                        fit["beta"], fit["views"], fit["beta"], fit["views"],
                        head=args["head"], check=heldout, kinds=["fresh"], credit=args["credit"])
    return args, folder / "index.html"


@pytest.mark.parametrize("heldout", [False, True])
def test_link_only_after_publication_and_dataset_preserved(tmp_path, monkeypatch, heldout):
    args, index = prepared(tmp_path, monkeypatch, heldout=heldout)
    folder = args["folder"]
    before = {p: p.read_bytes() for p in folder.iterdir()}
    assert b'href="linkage.html"' not in before[index]
    link_review.write(**args)
    assert (folder / "linkage.html").is_file()
    current = index.read_bytes()
    entry, = re.findall(rb'<div id="linkage">.*?</div>', current)
    assert entry.count(b'href="linkage.html"') == 1
    assert ("补照" if heldout else "建模照") in entry.decode()
    assert current.replace(entry, link_review._ENTRY.encode()) == before[index]
    assert all(p.read_bytes() == content for p, content in before.items() if p != index)
    payload = json.loads(current.decode().split('id="dataset">')[1].split("</script>")[0])
    assert payload["summary"]["credit"] == args["credit"]
    assert b'<img src="unsafe">' not in current
    link_review.write(**args)
    assert index.read_bytes() == current


@pytest.mark.parametrize("condition,notice", [
    ("not_eligible", "没有符合条件且成功对齐的补照"),
    ("missing_photo", "原照不可用"), ("identical", "没有可见变化")])
def test_no_unsupported_blind_vote_claim(tmp_path, monkeypatch, condition, notice):
    args, index = prepared(tmp_path, monkeypatch, heldout=True, reference=condition != "missing_photo")
    if condition == "not_eligible":
        args["result"]["views"] = []
        args["result"]["linkage"]["views"] = []
    if condition == "identical":
        del args["result"]["views"][0]["linkage"]
    link_review.write(**args)
    assert notice in index.read_text(encoding="utf8")


@pytest.mark.parametrize("condition", ["missing", "legacy", "unrelated", "user_edit", "missing_metrics",
                                       "wrong_metrics", "wrong_scope", "changed_rows", "invalid_encoding"])
def test_skip_unmatched_or_older_main_page(tmp_path, monkeypatch, condition):
    args, index = prepared(tmp_path, monkeypatch)
    metrics = index.with_name("metrics.json")
    if condition == "missing":
        index.unlink()
    elif condition == "legacy":
        index.write_bytes(index.read_bytes().replace(link_review._ENTRY.encode(), b""))
    elif condition == "unrelated":
        index.write_text("user file " + link_review._ENTRY, encoding="utf8")
    elif condition == "user_edit":
        index.write_bytes(index.read_bytes().replace(b"<main>", b"<main>edited"))
    elif condition == "missing_metrics":
        metrics.unlink()
    elif condition == "wrong_metrics":
        metrics.write_text("{}", encoding="utf8")
    elif condition == "wrong_scope":
        args["heldout"] = True
    elif condition == "changed_rows":
        args["rows"][0]["path"] = str(tmp_path / "different.jpg")
    else:
        index.write_bytes(b"\xff\xfe")
    original = index.read_bytes() if index.is_file() else None
    link_review.write(**args)
    assert (index.read_bytes() if index.is_file() else None) == original


@pytest.mark.parametrize("name", ["linkage.html", "index.html"])
def test_interrupted_page_publish_never_exposes_an_unfinished_link(tmp_path, monkeypatch, name):
    args, index = prepared(tmp_path, monkeypatch)
    original = index.read_bytes()
    replace = Path.replace

    def fail(path, destination):
        if destination.name == name:
            raise OSError("simulated interruption")
        return replace(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="interruption"):
            link_review.write(**args)
    assert index.read_bytes() == original
    assert not list(index.parent.glob("tmp*"))
    link_review.write(**args)
    assert index.read_bytes().count(b'href="linkage.html"') == 1


@pytest.mark.parametrize("name", ["index.html", "metrics.json", "linkage.html", "review"])
def test_redirects_do_not_alter_another_file_or_page(tmp_path, monkeypatch, name):
    args, index = prepared(tmp_path, monkeypatch)
    before = index.read_bytes()
    target = index.parent if name == "review" else index.with_name(name)
    foreign = tmp_path / "foreign"
    foreign.write_bytes(b"outside")
    resolve = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda p, *a, **kw: foreign if p == target else resolve(p, *a, **kw))
    if name in ("index.html", "metrics.json"):
        link_review.write(**args)
    else:
        with pytest.raises(ValueError):
            link_review.write(**args)
    assert index.read_bytes() == before and foreign.read_bytes() == b"outside"


@pytest.mark.parametrize("stamp", ["run.json", "result.json"])
def test_finalized_directories_are_immutable(tmp_path, monkeypatch, stamp):
    args, index = prepared(tmp_path, monkeypatch, heldout=stamp == "result.json")
    (tmp_path / stamp).write_text('{"status":"ready"}', encoding="utf8")
    before = {p: p.read_bytes() for p in index.parent.iterdir()}
    with pytest.raises(ValueError):
        link_review.write(**args)
    assert {p: p.read_bytes() for p in index.parent.iterdir()} == before
