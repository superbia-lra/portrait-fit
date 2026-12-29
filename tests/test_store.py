import json
from pathlib import Path
import pytest


def store():
    from portrait_fit import store as st
    return st


def sample(tmp_path):
    st = store()
    root = tmp_path / "李 · Project"
    st.initialize(root)
    return root


def stage(root, st, parent=None):
    folder = st.begin(root, parent=parent)
    (folder / "observations.json").write_text("[]", encoding="utf8")
    (folder / "fit.npz").write_bytes(b"example")
    (folder / "head.blend").write_bytes(b"example")
    st.save(folder / "reopen.json", {"ok": True, "run_id":st.load(folder/"run.json")["run_id"]})
    st.checkpoint(folder, "scene", ["observations.json", "head.blend", "fit.npz", "reopen.json"])
    return folder


def test_no_overwrite_or_implicit_project_on_check(tmp_path):
    st = store()
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "file").write_text("precious")
    with pytest.raises(ValueError):
        st.initialize(existing)
    assert (existing/"file").read_text() == "precious"
    root = tmp_path / "missing"
    with pytest.raises((FileNotFoundError, ValueError)):
        st.version(root)
    assert not root.exists()


def test_unfinished_version_cannot_replace_pointers_or_be_selected(tmp_path):
    st = store()
    root = sample(tmp_path)
    folder = st.begin(root)
    assert folder.name == "v001"
    assert st.state(root)["recommended"] is None
    with pytest.raises(ValueError):
        st.finish(folder, recommend=True)
    assert st.state(root)["recommended"] is None
    with pytest.raises(ValueError):
        st.version(root)
    with pytest.raises(ValueError):
        st.select(root, folder.name, action="adopt")
    with pytest.raises(ValueError):
        st.version(root, "../versions/v001")
    fresh = stage(root, st)
    assert fresh.name == "v002"
    st.finish(fresh, recommend=True)
    assert st.version(root) == fresh
    assert st.state(root)["adopted"] is None


def test_hand_edit_is_never_overwritten_or_reused(tmp_path):
    st = store()
    root = sample(tmp_path)
    folder = stage(root, st)
    st.finish(folder, recommend=True)
    (folder/"head.blend").write_bytes(b"manual eyelid")
    with pytest.raises(ValueError, match="head.blend"):
        st.version(root)
    assert (folder/"head.blend").read_bytes() == b"manual eyelid"
    assert st.state(root)["adopted"] is None


def test_run_identity_must_match_before_finish_and_after_move(tmp_path):
    st = store()
    root = sample(tmp_path)
    bad = stage(root, st)
    st.save(bad/"reopen.json", {"run_id": "old", "ok": True})
    st.checkpoint(bad, "scene", ["reopen.json"])
    with pytest.raises(ValueError):
        st.finish(bad, recommend=True)
    one = stage(root, st)
    st.finish(one, recommend=True)
    relocated = tmp_path / "moved"
    assert root.resolve().parent == relocated.resolve().parent == tmp_path.resolve()
    root.rename(relocated)
    assert st.version(relocated).name == one.name


def test_adopt_is_explicit_rollback_keeps_every_version(tmp_path):
    st = store()
    root = sample(tmp_path)
    a = stage(root, st)
    st.finish(a, recommend=True)
    st.select(root, a.name, action="adopt")
    b = stage(root, st, a.name)
    st.finish(b, recommend=False)
    assert st.state(root)["recommended"] == st.state(root)["adopted"] == a.name
    st.select(root, b.name, action="adopt")
    assert st.version(root) == b
    st.select(root, a.name, action="rollback")
    assert st.version(root) == a and st.version(root, b.name) == b
    assert len(st.state(root)["history"]) >= 3
    with pytest.raises(ValueError):
        st.finish(a, recommend=False)
    with pytest.raises(ValueError):
        st.checkpoint(a, "scene", ["head.blend"])


def test_first_use_registered_before_evaluation_and_never_reset(tmp_path):
    st = store()
    root = sample(tmp_path)
    folder = stage(root, st)
    dev = {"sha256":"a","pixel_hash":" A","group":"shoot1","dhash":"0000000012348765"}
    st.save(folder/"observations.json",[dev])
    st.checkpoint(folder, "observed", ["observations.json"])
    st.finish(folder, recommend=True)
    first = {"sha256":"b","pixel_hash":"B","group":"shoot2","dhash":"aa00ab800000abcf"}
    unknown = dict(first, sha256="c", pixel_hash="C", group="unknown", dhash="3232123288881234")
    same = dict(first, sha256="d", pixel_hash="D", group="shoot1")
    flip = dict(first, sha256="e", pixel_hash=" A", group="renamed")
    before = (root/"project.json").read_bytes()
    check = st.freeze(root, [folder], [first, unknown, same, flip], {"alignment":["lip"]})
    snap = st.load(check/"freeze.json")
    assert [s["kind"] for s in snap["sources"]] == ["fresh","unverified","recheck","recheck"]
    assert (root/"project.json").read_bytes() == before
    assert not (check/"result.json").exists()
    with pytest.raises(ValueError):
        st.resume_check(root, check.name, {"alignment":["chin"]})
    assert st.resume_check(root, check.name, {"alignment":["lip"]}) == check
    again = st.freeze(root,[folder],[first,dict(first,sha256="f",pixel_hash="F")],{})
    assert {s["kind"] for s in st.load(again/"freeze.json")["sources"]} == {"recheck"}
    assert (root/"project.json").read_bytes() == before


def test_near_duplicate_cannot_cross_group_by_resizing(tmp_path):
    st = store()
    root = sample(tmp_path)
    folder = stage(root, st)
    st.finish(folder, recommend=True)
    source = {"sha256":"A","pixel_hash":"aa","group":"one","dhash":"a00012348765ffff"}
    second = {"sha256":"B","pixel_hash":"bb","group":"two","dhash":"a00012348765fffe"}
    st.freeze(root,[folder],[source],{})
    snap = st.load(st.freeze(root,[folder],[second],{})/"freeze.json")
    assert snap["sources"][0]["kind"] == "recheck"


def test_cropped_mirror_reencoded_photo_and_sibling_group_are_not_independent(tmp_path):
    import numpy as np
    import cv2
    from PIL import Image
    from portrait_fit.image_io import difference_hashes
    st = store()
    root = sample(tmp_path)
    f = stage(root, st)
    rng = np.random.default_rng(784)
    def scene():
        return cv2.resize(rng.integers(0,251,(97,146,3),np.uint8),(960,640),interpolation=cv2.INTER_CUBIC)

    def snap(a, group, name):
        path = tmp_path/name
        Image.fromarray(a).save(path,quality=85)
        x,y = difference_hashes(a)
        return dict(sha256=st.digest(path),path=str(path),group=group,dhash=x,dhash_mirror=y)
    raw = scene()
    old = snap(raw,"session A","img1.png")
    st.save(f/"observations.json",[old])
    st.checkpoint(f,"observed",["observations.json"])
    st.finish(f,recommend=True)
    copy = snap(cv2.resize(raw[74:526,95:698, :][:,::-1],(482,362)),"renamed","img2.jpg")
    pair = snap(scene(),"renamed","img3.png")
    other = snap(scene(),"session C","img4.png")
    first = st.load(st.freeze(root,[f],[copy,pair,other],{})/"freeze.json")
    assert [s["kind"] for s in first["sources"]]==["recheck","recheck","fresh"]
    assert all("path" not in s for s in first["sources"])
    copy2=snap(raw[74:526,105:740],"new title","img5.jpg")
    next_check = st.freeze(root,[f],[copy2],{})
    assert st.load(next_check/"freeze.json")["sources"][0]["kind"]=="recheck"
    # Missing old images make crop provenance uncertain, never newly independent.
    Path(old["path"]).rename(tmp_path/"unplugged.png")
    loose=snap(scene(),"session Z","img6.jpg")
    assert st.load(st.freeze(root,[f],[loose],{})/"freeze.json")["sources"][0]["kind"]=="unverified"


def test_tamper_fails_closed_and_checkpoint_paths_are_scoped(tmp_path):
    st = store()
    root = sample(tmp_path)
    f = stage(root, st)
    with pytest.raises(ValueError):
        st.checkpoint(f,"other",["../../project.json"])
    st.finish(f, recommend=True)
    run = st.load(f/"run.json")
    run["hashes"].pop("head.blend")
    st.save(f/"run.json", run)
    with pytest.raises(ValueError):
        st.version(root)

