"""Integration tests for applying the new pass to existing and new portraits."""
from pathlib import Path

import numpy as np
import pytest

from portrait_fit import detail, manual, motion, soft, store, workflow
from portrait_fit.head import load_head
from test_detail import fixture
from test_soft import shape
from test_session import fake_scene, no_scene


@pytest.fixture(autouse=True)
def no_raster(monkeypatch):
    from portrait_fit import likeness, review, tissue_review
    for m in (likeness, review, tissue_review):
        monkeypatch.setattr(m,"render",lambda *a,**kw:b"static preview")


def begin(tmp_path, monkeypatch, *, v02=True):
    h = load_head()
    target = shape(h,"malar",x=.12,y=-.075)+shape(h,"buccal",y=.116)
    rows, beta, views = fixture(h,h.anchors(target),(0,-20,20))
    for i,row in enumerate(rows):
        name = tmp_path/f"photo{i}.jpg"
        name.write_bytes(str(i).encode())
        row.update(path=str(name),sha256=store.digest(name),option={},reason="")
    monkeypatch.setattr(workflow,"choose",lambda *a,**k:dict(converged=True,method="joint",
            beta=beta.tolist(), views=views, base_views=views, skipped=[],diagnostics={},selection={}))
    root=tmp_path/"head"
    before=workflow.build(root,rows,None,scene_fn=fake_scene,v02=v02)
    return root,before


def test_upgrade_preserves_guide_and_cameras_and_checks_packed_mesh(tmp_path,monkeypatch):
    root,before=begin(tmp_path,monkeypatch)
    h=load_head()
    old=store.load(before/"solution.json")
    assert "tissue" not in old
    for key in ("choose","brows"):
        monkeypatch.setattr(workflow,key,lambda *a,**kw:pytest.fail("must preserve original"))
    got={}
    def scene(*a,**k):
        got.update(k)
        return fake_scene(*a,**k)
    new=workflow.tissue(root,None,version=before.name,scene_fn=scene)
    assert store.version(root)==before and store.load(new/"run.json")["operation"]=="tissue"
    sol=store.load(new/"solution.json")
    assert sol["tissue"]["applied"] and sol["detail"]==old["detail"] and sol["beta"]==old["beta"]
    assert (new/"review/tissue.html").is_file() and "tissue.html" in (new/"review/index.html").read_text(encoding="utf8")
    assert set(got["sculpt"])=={"orbital","malar","buccal","chin_pad"}
    field=soft.offset(h,sol)
    np.testing.assert_allclose(sum(got["tissue"].values()),field)
    for v,w in zip(old["views"],sol["views"]):
        assert v == {k:value for k,value in w.items() if k!="motion"}
    b=workflow._load_beta(new,h)
    with np.load(new/"fit.npz",allow_pickle=False) as p:
        np.testing.assert_allclose(p["tissue_cm"],field)
        np.testing.assert_allclose(p["model_cm"],manual.overlay(h,sol).deform(b))
    path=workflow.export_obj(root,tmp_path/"obj",version=new.name)
    xyz=[r.split()[1:] for r in (path/"head.obj").read_text().splitlines() if r.startswith("v ")]
    np.testing.assert_allclose(np.asarray(xyz,float),manual.overlay(h,sol).deform(b),atol=1.e-7)
    with pytest.raises(ValueError,match="重复"):
        workflow.tissue(root,None,version=new.name,scene_fn=scene)
    assert len(store.state(root)["versions"])==2


def test_new_templates_only_and_manual_roundtrip(tmp_path,monkeypatch):
    root,auto=begin(tmp_path,monkeypatch,v02=False)
    h=load_head()
    sol=store.load(auto/"solution.json")
    delta=soft.offset(h,sol)
    assert delta.any()
    reset=workflow.refine(root,None,version=auto.name,only=["lips"],scene_fn=fake_scene)
    selected=store.load(reset/"solution.json")
    assert "tissue" not in selected and not any("motion" in v for v in selected["views"])
    edited=tmp_path/"edit.blend"
    edited.write_bytes(b"fixture")
    manual_shift=-.5*delta
    manual_shift[2500,0] += .004
    monkeypatch.setattr(manual,"extract",lambda *a,**kw:(manual_shift,np.zeros(len(h.dV))))
    manual_folder=manual.capture(root,edited,None,version=auto.name,scene_fn=fake_scene)
    saved=store.load(manual_folder/"solution.json")
    assert saved["method"]=="manual" and saved["tissue"]==sol["tissue"]
    np.testing.assert_allclose(manual.overlay(h,saved).V,manual.overlay(h,sol).V+manual_shift)
    with pytest.raises(ValueError,match="手改|锁定"):
        workflow.tissue(root,None,version=manual_folder.name,scene_fn=fake_scene)


@pytest.mark.parametrize("interrupted",["observed","fit"])
def test_retry_keeps_parent_and_does_not_repeat_accepted_pass(tmp_path,monkeypatch,interrupted):
    root,base=begin(tmp_path,monkeypatch)
    real=soft.compute
    if interrupted=="observed":
        def fail(*a,**kw):
            raise RuntimeError("interruption during tissue")
        monkeypatch.setattr(soft,"compute",fail)
    with pytest.raises(RuntimeError,match="interruption"):
        workflow.tissue(root,None,scene_fn=no_scene)
    broken=base.parent/"v002"
    assert store.load(broken/"run.json")["stage"]==interrupted
    monkeypatch.setattr(soft,"compute",real if interrupted=="observed" else lambda *a,**k:pytest.fail("second solve"))
    result=workflow.resume(root,"v002",None,scene_fn=fake_scene)
    assert result.name=="v003" and store.version(root)==base
    assert store.load(result/"solution.json")["tissue"]["applied"]
    assert store.load(result/"run.json")["operation"]=="tissue"


def test_numeric_archive_rejects_dropped_layer_and_reordered_camera(tmp_path,monkeypatch):
    root,folder=begin(tmp_path,monkeypatch,v02=False)
    h=load_head()
    with np.load(folder/"fit.npz") as q:
        params=dict(q)
    for key in ("tissue_cm","original_indices","R","t","expression","K","motion_cm"):
        broken=dict(params)
        if key=="R":
            broken[key]=params[key][::-1]
        else:
            del broken[key]
        np.savez_compressed(folder/"fit.npz",**broken)
        with pytest.raises(ValueError,match="参数|网格"):
            workflow._load_beta(folder,h)


@pytest.mark.parametrize("key",["parent","half","schema"])
def test_incomplete_upgrade_still_requires_parent_and_coherent_archive(tmp_path,monkeypatch,key):
    root,base=begin(tmp_path,monkeypatch)
    with pytest.raises(RuntimeError,match="interruption"):
        workflow.tissue(root,None,scene_fn=no_scene)
    file=base.parent/"v002/run.json"
    run=store.load(file)
    if key=="parent":
        run["parent_run_sha256"]="0"*64
    elif key=="half":
        del run["hashes"]["fit.npz"]
    else:
        run["tissue_schema"]="invalid"
    store.save(file,run)
    with pytest.raises(ValueError,match="检查点|父版"):
        workflow.resume(root,"v002",None,scene_fn=fake_scene)
    assert not (base.parent/"v003").exists()


