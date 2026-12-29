"""Project-level API, including CLI-independent failure and resumption checks."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest

from portrait_fit import store
from portrait_fit.head import load_head
from portrait_fit.camera import intrinsics, project


def api():
    import portrait_fit.workflow as work
    return work


def sample(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    p=tmp_path/"a.jpg"
    p.write_bytes(b"single test photo (observation supplied)")
    h=load_head()
    K=intrinsics(600,750,1520)
    R=np.diag([1.,-1.,-1.])
    t=np.array([0.,0.,72.])
    xy=np.zeros((478,2))
    xy[h.ids]=project(h.L,K,R,t)
    weights=np.zeros(478)
    weights[h.ids]=1.
    r=dict(path=str(p.resolve()),status="ok",reason="",sha256=store.digest(p),pixel_hash="a",
           width=600,height=750,group="test",transform={},weights=weights.tolist(),source="detector",
           xy=xy.tolist(),option={"group":"test"})
    return p,[r]


def no_scene(*args,**kwargs):
    raise RuntimeError("test interruption before Blender verification")


def fake_scene(folder,head,beta,views,rows,run_id,blender,**options):
    # Only the state machine uses this seam. Real Blender checks live in test_scene.
    (folder/"scene-data").mkdir(exist_ok=True)
    store.save(folder/"scene-data"/"scene.json",dict(run_id=run_id))
    (folder/"head.blend").write_bytes(b"version-specific test fixture")
    store.save(folder/"reopen.json",dict(ok=True, run_id=run_id))
    return []


def test_no_photos_does_not_fabricate_identity(tmp_path):
    work=api()
    root=tmp_path/"unknown"
    with pytest.raises(ValueError):
        work.build(root,[],None,scene_fn=fake_scene)
    assert not root.exists()
    p,rows=sample(tmp_path)
    rows[0]["status"]="skip"
    rows[0]["reason"]="no_face"
    with pytest.raises(ValueError):
        work.build(root,rows,None,scene_fn=fake_scene)
    assert not list(root.glob("versions/*/head.blend"))


def test_missing_asset_leaves_new_project_path_available(tmp_path,monkeypatch):
    work=api()
    root=tmp_path/"new-project"
    _,rows=sample(tmp_path)
    def missing():
        raise FileNotFoundError("head_v1.npz")
    monkeypatch.setattr(work,"load_head",missing)
    with pytest.raises(FileNotFoundError,match="head_v1"):
        work.build(root,rows,None,scene_fn=fake_scene)
    assert not root.exists()


def test_interrupted_build_resumes_new_folder_without_rewriting(tmp_path):
    w=api()
    root=tmp_path/"project"
    p,rows=sample(tmp_path)
    with pytest.raises(RuntimeError,match="interruption"):
        w.build(root,rows,None,scene_fn=no_scene)
    old=root/"versions"/"v001"
    old_files={f:store.digest(f) for f in old.rglob("*") if f.is_file()}
    assert (old/"fit.npz").is_file() and store.state(root)["recommended"] is None
    new=w.resume(root,"v001",None,scene_fn=fake_scene)
    assert new.name=="v002" and store.version(root)==new
    assert all(store.digest(f)==d for f,d in old_files.items())
    assert store.load(new/"run.json")["resumed_from"]=="v001"
    assert (new/"review"/"index.html").exists()
    assert (new/"scene-data"/"brows.npz").exists()
    assert (new/"review"/"features.png").read_bytes().startswith(b"\x89PNG")
    assert store.load(new/"review"/"metrics.json")["brow_sources"]==1
    assert store.load(new/"review"/"metrics.json")["views"][0]["macro"]["common"]>0
    assert store.load(new/"solution.json")["coarse"]["converged"]
    assert store.load(new/"review"/"macro.json")[0]["mode"]=="development"
    assert "features.png" in (new/"review"/"index.html").read_text(encoding="utf8")
    assert not Path(store.load(new/"observations.json")[0]["path"]).is_absolute()
    assert store.load(new/"run.json")["project_id"]==store.state(root)["project_id"]
    with pytest.raises(ValueError):
        w.resume(root,"v002",None,scene_fn=fake_scene)


def test_resume_rejects_changed_original_and_mismatched_fit(tmp_path):
    w=api()
    root=tmp_path/"project"
    p,rows=sample(tmp_path)
    with pytest.raises(RuntimeError):
        w.build(root,rows,None,scene_fn=no_scene)
    p.write_bytes(b"another file")
    with pytest.raises(ValueError):
        w.resume(root,"v001",None,scene_fn=fake_scene)
    assert store.state(root)["recommended"] is None


def test_check_and_revision_isolate_files_and_reuse_ledger(tmp_path):
    w=api()
    root=tmp_path/"project"
    p,rows=sample(tmp_path)
    folder=w.build(root,rows,None,scene_fn=fake_scene)
    store.select(root,"v001",action="adopt")
    protected={f:store.digest(f) for f in root.rglob("*") if f.is_file()}
    check=w.check(root,rows)
    assert check.is_relative_to(root/"checks")
    assert store.load(check/"freeze.json")["sources"][0]["kind"]=="recheck"
    assert all(store.digest(f)==d for f,d in protected.items())
    assert (check/"result.json").exists()
    assert store.load(check/"review"/"macro.json")[0]["mode"]=="check"
    assert "macro" in store.load(check/"alignment.json")
    assert store.load(check/"freeze.json")["protocol"]["macro"]
    second=w.revise(root,rows,None,scene_fn=fake_scene)
    assert store.load(second/"run.json")["parent"]=="v001"
    assert store.version(root)==folder
    assert store.state(root)["recommended"]=="v001"
    assert store.state(root)["adopted"]=="v001"
    assert len(list((root/"checks").glob("*/result.json")))==2
    assert store.load(second/"run.json")["precheck"].startswith("c")


def test_export_allowlist_has_no_photo_or_paths(tmp_path):
    w=api()
    root=tmp_path/"project"
    p,rows=sample(tmp_path)
    w.build(root,rows,None,scene_fn=fake_scene)
    out=tmp_path/"mesh"
    w.export_obj(root,out)
    assert {z.name for z in out.iterdir()}=={"head.obj","SOURCE.md","manifest.json"}
    text=(out/"head.obj").read_text(encoding="utf8")
    assert "mtllib" not in text and str(tmp_path) not in text and "a.jpg" not in text
    assert sum(line.startswith("v ") for line in text.splitlines())==len(load_head().V)
    assert sum(line.startswith("f ") for line in text.splitlines())==len(load_head().F)
    with pytest.raises((FileExistsError,ValueError)):
        w.export_obj(root,out)

