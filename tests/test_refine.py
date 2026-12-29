"""Exercise reversible likeness layers in the same form used for a saved project."""
import json
from pathlib import Path
import re

import numpy as np
import pytest

from portrait_fit import cli, detail, manual, store, workflow
from portrait_fit.head import load_head
from test_detail import fixture
from test_session import fake_scene, no_scene


def portrait(tmp_path,monkeypatch,classic=False):
    h = load_head()
    target = np.zeros_like(h.L)
    target[np.isin(h.ids,[37,267,39,269]),1] = .1
    target[np.isin(h.ids,[1,4,94,2]),2] = .11
    rows, beta, views = fixture(h,target)
    for i,row in enumerate(rows):
        name = tmp_path/f"photo{i}.jpg"
        name.write_bytes(str(i).encode())
        row.update(path=str(name),sha256=store.digest(name),option={},reason="")
    def choose(*a,**kwargs):
        return dict(converged=True,method="joint",beta=beta.tolist(),views=views,base_views=views,
                    skipped=[],diagnostics={},selection={"fallback":False})
    monkeypatch.setattr(workflow,"choose",choose)
    root=tmp_path/"model"
    opts={"classic":True} if classic else {}
    return root, workflow.build(root,rows,None,scene_fn=fake_scene,**opts)


def test_new_projects_get_a_reversible_layer_and_blind_local_review(tmp_path,monkeypatch):
    h=load_head()
    root,current=portrait(tmp_path,monkeypatch)
    saved=store.load(current/"solution.json")
    d=detail.offset(h,saved)
    assert d.any() and saved["detail"]["applied"]
    with np.load(current/"fit.npz",allow_pickle=False) as z:
        np.testing.assert_allclose(d,z["detail_cm"])
        np.testing.assert_allclose(z["model_cm"],h.deform(z["beta"])+d+z["manual"])
    np.testing.assert_allclose(manual.overlay(h,saved).deform(saved["beta"]),h.V+d)
    page=(current/"review/likeness.html").read_text(encoding="utf-8")
    assert str(root) not in page and "raw_xy" not in page
    pack=json.loads(re.search(r'<script[^>]+id="dataset"[^>]*>(.*?)</script>',page,re.S)[1])
    assert len(pack["cards"])==3
    for card in pack["cards"]:
        assert card["ref"] and card["before"]!=card["after"]
        assert set(card["focus"])=={"eyes","nose","mouth"}
        for x,y,w,k in card["focus"].values():
            assert min(x,y)>=0. and min(w,k)>.01 and x+w<=1.00001 and y+k<=1.00001
        for key in ("before","after","brow","gaze","full"):
            if card[key]:
                assert (current/"review"/card[key]).read_bytes()[:4]==b"\x89PNG"
    assert cli._summary(current,scene=True)["likeness_review"].endswith("likeness.html")
    assert "likeness.html" in (current/"review/index.html").read_text(encoding="utf-8")
    assert store.version(root)==current


def test_refine_freezes_original_camera_identity_and_pointer(tmp_path,monkeypatch):
    root,base=portrait(tmp_path,monkeypatch,classic=True)
    old=store.load(base/"solution.json")
    assert "detail" not in old
    assert not (base/"review/likeness.html").exists()
    previous=store.digest(base/"head.blend")
    monkeypatch.setattr(workflow,"choose",lambda *a,**k:pytest.fail("broad shape refit"))
    got={}
    def scene(*a,**k):
        got.update(k)
        return fake_scene(*a,**k)
    refined=workflow.refine(root,None,scene_fn=scene)
    assert store.load(refined/"run.json")["operation"]=="refine"
    new=store.load(refined/"solution.json")
    assert new["beta"]==old["beta"]
    for a,b in zip(old["views"],new["views"]):
        for key in ("K","R","t","expression","used_ids"):
            assert a[key]==b[key]
    assert got["likeness"] and got["detail"].any()
    assert store.version(root)==base and store.digest(base/"head.blend")==previous
    assert not list((root/"checks").glob("c*"))
    dest=workflow.export_obj(root,tmp_path/"export",version=refined.name)
    xyz=np.array([line.split()[1:] for line in (dest/"head.obj").read_text().splitlines()
                  if line.startswith("v ")],float)
    with np.load(refined/"fit.npz",allow_pickle=False) as archive:
        np.testing.assert_allclose(archive["model_cm"],xyz,atol=1.e-7)
    with pytest.raises(ValueError,match="精修"):
        workflow.refine(root,None,version=refined.name,scene_fn=scene)


def test_interruption_does_not_repeat_detail(tmp_path,monkeypatch):
    root,base=portrait(tmp_path,monkeypatch,classic=True)
    with pytest.raises(RuntimeError,match="interruption"):
        workflow.refine(root,None,scene_fn=no_scene)
    failed=base.parent/"v002"
    solution=store.load(failed/"solution.json")
    monkeypatch.setattr(detail,"compute",lambda *a,**k:pytest.fail("multiple passes"))
    fresh=workflow.resume(root,"v002",None,scene_fn=fake_scene)
    assert store.load(fresh/"solution.json")==solution and fresh.name=="v003"
    assert store.version(root)==base and store.load(fresh/"run.json")["operation"]=="refine"


def test_manual_overlay_and_refine_rejection(tmp_path,monkeypatch):
    root,base=portrait(tmp_path,monkeypatch)
    h=load_head()
    copy=tmp_path/"input.blend"
    copy.write_bytes(b"separate")
    delta=np.zeros_like(h.V)
    delta[2500,0]=.004
    monkeypatch.setattr(manual,"extract",lambda *a,**k:(delta,np.zeros(len(h.dV))))
    edited=manual.capture(root,copy,None,scene_fn=fake_scene)
    original=store.load(base/"solution.json")
    saved=store.load(edited/"solution.json")
    assert original["detail"]==saved["detail"]
    np.testing.assert_allclose(manual.overlay(h,saved).V, h.V+detail.offset(h,original)+delta)
    with pytest.raises(ValueError,match="手改|锁定"):
        workflow.refine(root,None,version=edited.name,scene_fn=fake_scene)
    assert len(store.state(root)["versions"])==2


def test_cli_new_and_refine():
    assert cli._parse(["refine","--project","P","--version","v001"]).verb=="refine"
    assert cli._parse(["new","--classic","--project","P","--photos","A"]).classic
    with pytest.raises(cli.UsageError):
        cli._parse(["check","--classic","--project","P","--photos","A"])
