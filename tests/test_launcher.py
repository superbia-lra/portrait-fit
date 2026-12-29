from pathlib import Path
import json
from types import SimpleNamespace
import pytest


def test_no_folder_creates_no_project(tmp_path,monkeypatch):
    import start
    monkeypatch.setattr(start,"pick",lambda:None)
    assert start.main(["--lab",str(tmp_path),"--no-open"])==0
    assert not list(tmp_path.iterdir())


def test_drag_path_with_spaces_sends_exactly_one_new_request(tmp_path,monkeypatch):
    import start
    photos=tmp_path/"测试 & 例图"
    photos.mkdir()
    invocations=[]
    def run(args,**kw):
        invocations.append(args)
        assert "shell" not in kw or not kw["shell"]
        root=Path(args[args.index("--project")+1])
        assert root.parent==tmp_path/"portraits"
        assert not root.exists()
        (root/"versions"/"v001"/"review").mkdir(parents=True)
        (root/"versions"/"v001"/"review"/"index.html").write_text("offline")
        (root/"versions"/"v001"/"head.blend").write_bytes(b"test")
        (root/"project.json").write_text(json.dumps(dict(recommended="v001")))
        return SimpleNamespace(returncode=0,stdout='{"ok":true}',stderr="")
    monkeypatch.setattr(start.subprocess,"run",run)
    assert start.main(["--lab",str(tmp_path),"--no-open",str(photos)])==0
    assert len(invocations)==1
    cmd=invocations[0]
    assert "--small-faces" in cmd
    assert "new" in cmd and cmd[cmd.index("--photos")+1]==str(photos)
    assert cmd[cmd.index("--lab")+1]==str(tmp_path)


@pytest.mark.parametrize("state,no_open", [("ready", False), ("ready", True),
                                         ("absent", False), ("empty", False),
                                         ("redirected", False), ("unreadable", False)])
def test_linkage_is_printed_only_for_this_version_and_main_page_still_opens(
        tmp_path, monkeypatch, capsys, state, no_open):
    import start
    opened = []
    pages = []
    foreign = tmp_path / "unrelated.html"
    foreign.write_text("unrelated", encoding="utf8")
    resolve = Path.resolve

    def child(cmd, **kwargs):
        root = Path(cmd[cmd.index("--project") + 1])
        folder = root / "versions/v001"
        review = folder / "review"
        review.mkdir(parents=True)
        (folder / "head.blend").write_bytes(b"test")
        (review / "index.html").write_text("main", encoding="utf8")
        linked = review / "linkage.html"
        if state != "absent":
            linked.write_text("" if state == "empty" else "linked", encoding="utf8")
        if state in ("redirected", "unreadable"):
            def target(p, *a, **k):
                if p != linked:
                    return resolve(p, *a, **k)
                if state == "unreadable":
                    raise OSError("optional page unavailable")
                return foreign
            monkeypatch.setattr(Path, "resolve", target)
        pages.append(review)
        (root / "project.json").write_text(json.dumps(dict(recommended="v001")), encoding="utf8")
        return SimpleNamespace(returncode=0, stdout=json.dumps(dict(ok=True, linkage_review=str(foreign))))

    monkeypatch.setattr(start, "os", SimpleNamespace(name="nt", getenv=lambda _: None, startfile=opened.append))
    monkeypatch.setattr(start, "pick", lambda: str(tmp_path))
    monkeypatch.setattr(start.subprocess, "run", child)
    flags = ["--no-open"] if no_open else []
    assert start.main(["--lab", str(tmp_path), *flags]) == 0
    review, = pages
    out = capsys.readouterr().out
    assert ("表情联动 " + str(review / "linkage.html") in out) == (state == "ready")
    assert str(foreign) not in out
    assert opened == ([] if no_open else [str(review / "index.html")])


def test_invalid_project_does_not_leave_a_success_claim(tmp_path,monkeypatch):
    import start
    monkeypatch.setattr(start.subprocess,"run",lambda *a,**k:SimpleNamespace(
                  returncode=1,stdout='{"message":"no face"}',stderr=""))
    assert start.main(["--lab",str(tmp_path),"--no-open",str(tmp_path)])!=0


@pytest.mark.parametrize("args", [[""],["   "],["--lab","","private.jpg"],
                                  ["--private-name.jpg"],["--la","private.jpg","x"]])
def test_empty_or_invalid_paths_are_never_reinterpreted_as_working_directory(args,monkeypatch,capsys):
    import start
    monkeypatch.setattr(start,"pick",lambda:pytest.fail("asked for folder on invalid invocation"))
    monkeypatch.setattr(start.subprocess,"run",lambda *a,**k:pytest.fail("started on bad input"))
    assert start.main([*args,"--no-open"])!=0
    out=capsys.readouterr()
    assert "private" not in out.out+out.err


def test_invalid_runtime_is_sanitized(tmp_path,monkeypatch,capsys):
    import start
    monkeypatch.setattr(start,"ROOT",tmp_path)
    (tmp_path/"runtime.json").write_text("[]")
    monkeypatch.setattr(start.subprocess,"run",lambda *a,**k:pytest.fail("unexpected child"))
    assert start.main(["private.jpg","--no-open"])!=0
    out=capsys.readouterr()
    assert "private" not in out.out+out.err and "runtime.json" in out.out+out.err

