"""Per-region reductions are independent, bounded and survive explicit capture."""
import json
from pathlib import Path
import subprocess
import numpy as np
import pytest

from portrait_fit import detail,manual,workflow,store
from portrait_fit.head import load_head
from test_refine import portrait
from test_session import fake_scene
from test_scene import BLENDER


@pytest.fixture(autouse=True)
def focus_on_saved_coordinates(monkeypatch):
    # HTML and PNG decoding are tested in test_refine. Here the data contract
    # and real Blender coordinates are the subject, not CPU rasterization.
    from portrait_fit import likeness,review
    for module in (likeness,review):
        monkeypatch.setattr(module,"render",lambda *a,**kw:b"unused preview")


def test_local_layers_add_up_and_reject_mixed_data(tmp_path,monkeypatch):
    h=load_head()
    root,base=portrait(tmp_path,monkeypatch)
    sol=store.load(base/"solution.json")
    parts=detail.components(h,sol)
    assert {"nose","lips"} <= set(parts)
    np.testing.assert_allclose(sum(parts.values()),detail.offset(h,sol),atol=1.e-10)
    assert not parts["nose"][h.V[:,1]<-7.,:].any()
    sol["detail"]["parts"]["nose"]["offsets"][0][0]+=.01
    with pytest.raises(ValueError,match="精修"):
        detail.components(h,sol)


def test_selective_refinement_uses_only_requested_regions_and_never_stacks(tmp_path,monkeypatch):
    root,base=portrait(tmp_path,monkeypatch)
    sol=store.load(base/"solution.json")
    proposed=workflow.refine(root,None,version=base.name,scene_fn=fake_scene,only=["lips"])
    other=store.load(proposed/"solution.json")
    assert other["beta"]==sol["beta"]
    assert other["detail"]["applied"]==["lips"] and other["detail"]["regions"]["nose"]["reason"]=="excluded"
    assert store.version(root)==base
    with pytest.raises(ValueError):
        workflow.refine(root,None,scene_fn=fake_scene,only=["unknown"])
    assert len(store.state(root)["versions"])==2


@pytest.mark.skipif(not BLENDER.is_file(),reason="Blender unavailable")
def test_blender_local_keys_match_and_partial_reset_becomes_manual(tmp_path,monkeypatch):
    from portrait_fit.scene import stage_scene
    h=load_head()
    root,original=portrait(tmp_path,monkeypatch,classic=True)
    auto=workflow.refine(root,BLENDER,version=original.name,resolution=96)
    sol=store.load(auto/"solution.json")
    parts=detail.components(h,sol)
    proof=store.load(auto/"reopen.json")
    assert set(proof["local_controls"]) == set(parts) and len(parts)>=2
    copy=tmp_path/"test.blend"
    code="""
import bpy,sys
path,copy=sys.argv[sys.argv.index("--")+1:]
bpy.ops.wm.open_mainfile(filepath=path,load_ui=False,use_scripts=False)
keys=bpy.data.objects["Head · 中性头模"].data.shape_keys.key_blocks
keys["Local · 减弱鼻部"].value=.6
bpy.ops.wm.save_as_mainfile(filepath=copy,compress=True)
"""
    cmd=[str(BLENDER),"--background","--factory-startup","--disable-autoexec","--python-exit-code","1",
         "--python-expr",code,"--",str(auto/"head.blend"),str(copy)]
    subprocess.run(cmd,timeout=100,capture_output=True,check=True)
    adopted=manual.capture(root,copy,BLENDER,version=auto.name,scene_fn=fake_scene)
    actual=store.load(adopted/"solution.json")
    assert actual["method"]=="manual"
    np.testing.assert_allclose(manual.displacement(h,actual),-.6*parts["nose"],atol=3.e-6)
    assert store.version(root)==original


def test_capture_drops_an_unsafe_optional_action_without_changing_camera_or_edit(tmp_path,monkeypatch):
    from portrait_fit import mimic,detail_guard
    h=load_head()
    # Simulate an inherited action that no longer fits the sculpt.
    pose=dict(schema="view-1",topology=h.fingerprint,areas=["eyes"],indices=[210],offsets=[[0.,.04,0.]])
    monkeypatch.setattr(mimic,"estimate",lambda *a:pose)
    root,base=portrait(tmp_path,monkeypatch)
    initial=store.load(base/"solution.json")
    assert all(v.get("pose") for v in initial["views"])
    changed=np.zeros_like(h.V)
    changed[2500,0]=.004
    copy=tmp_path/"edited.blend"
    copy.write_bytes(b"separate")
    monkeypatch.setattr(manual,"extract",lambda *a,**k:(changed,np.zeros(len(h.dV))))
    visited=[]
    def incompatible(model,beta,delta,expressions):
        np.testing.assert_allclose(model.V,h.V+detail.offset(h,initial)+changed)
        visited.append(True)
        return False
    monkeypatch.setattr(detail_guard,"safe_step",incompatible)
    result=manual.capture(root,copy,None,scene_fn=fake_scene)
    saved=store.load(result/"solution.json")
    assert len(visited)==len(initial["views"])
    assert saved["diagnostics"]["dropped_actions"]==[v["index"] for v in initial["views"]]
    assert all("pose" not in v for v in saved["views"])
    np.testing.assert_allclose(manual.displacement(h,saved),changed)
    for old,new in zip(initial["views"],saved["views"]):
        for key in ("K","R","t","expression"):
            assert old[key]==new[key]


