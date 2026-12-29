"""Moving one vertex on an explicit working copy must survive portable rebuilds."""
from pathlib import Path
import json
import numpy as np
import pytest
from portrait_fit.head import load_head
from portrait_fit import store, workflow
from test_session import sample, fake_scene


def example(monkeypatch,tmp_path):
    from portrait_fit import manual
    _, rows=sample(tmp_path)
    root=tmp_path/"portrait"
    first=workflow.build(root,rows,None,scene_fn=fake_scene)
    copy=tmp_path/"user copy.blend"
    copy.write_bytes(b"deliberate local corrections")
    h=load_head()
    j=int(h.tri[np.where(h.ids==159)[0][0],0])
    move=np.zeros_like(h.V)
    move[j,1]=.0075
    knobs=np.zeros(len(h.dV))
    knobs[h.shape_names.index("jaw_width")]=.08
    def supply(*args,**kw):
        return move,knobs
    monkeypatch.setattr(manual,"extract",supply)
    return root, first, copy, rows, move, knobs


def test_manual_copy_is_a_separate_candidate_and_export_preserves_vertex(monkeypatch,tmp_path):
    from portrait_fit import manual
    h=load_head()
    root,first,copy,rows,move,knobs=example(monkeypatch,tmp_path)
    original={p: store.digest(p) for p in first.rglob("*") if p.is_file()}
    old=store.load(first/"solution.json")
    beta=np.array(old["beta"])+knobs
    observed=[]
    def record(*args,**kw):
        observed.append(kw.get("manual"))
        return fake_scene(*args,**kw)
    updated=manual.capture(root,copy,None,scene_fn=record)
    assert updated.name=="v002" and store.version(root)==first
    assert all(store.digest(p)==d for p,d in original.items())
    assert copy.read_bytes()==b"deliberate local corrections"
    np.testing.assert_array_equal(observed[0],move)
    solution=store.load(updated/"solution.json")
    assert solution["method"]=="manual" and len(solution["manual"]["indices"])==1
    assert solution["manual"]["source_sha256"]==store.digest(copy)
    assert solution["views"]==old["views"]
    with np.load(updated/"fit.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["manual"],move)
        np.testing.assert_allclose(f["model_cm"],h.deform(beta)+move)
    store.select(root,"v002",action="adopt")
    dest=workflow.export_obj(root,tmp_path/"out")
    xyz=np.array([list(map(float,line.split()[1:])) for line in
                  (dest/"head.obj").read_text().splitlines() if line.startswith("v ")])
    np.testing.assert_allclose(xyz,h.deform(beta)+move,rtol=0,atol=1e-7)
    chk=workflow.check(root,rows,compare_to="v001")
    assert store.load(chk/"result.json")["versions"]==["v001","v002"]
    assert store.load(chk/"review"/"metrics.json")["method"]=="manual"
    with pytest.raises(ValueError,match="手改|锁定"):
        workflow.revise(root,rows,None,scene_fn=fake_scene)
    assert len(store.state(root)["versions"])==2


def test_in_place_edit_or_foreign_copy_cannot_overwrite_accepted_version(monkeypatch,tmp_path):
    from portrait_fit import manual
    root,first,copy,rows,move,knobs=example(monkeypatch,tmp_path)
    with pytest.raises(ValueError):
        manual.capture(root,first/"head.blend",None,scene_fn=fake_scene)
    move[0,0]=float("nan")
    with pytest.raises(ValueError):
        manual.capture(root,copy,None,scene_fn=fake_scene)
    assert store.version(root)==first and not (first.parent/"v002").exists()
    (first/"head.blend").write_bytes(b"modified in place")
    with pytest.raises(ValueError,match="head.blend"):
        manual.capture(root,copy,None,scene_fn=fake_scene)
    assert (first/"head.blend").read_bytes()==b"modified in place"


def test_control_only_edits_still_require_a_manual_branch(monkeypatch,tmp_path):
    from portrait_fit import manual
    root,first,copy,rows,move,knobs=example(monkeypatch,tmp_path)
    move.fill(0)
    result=manual.capture(root,copy,None,scene_fn=fake_scene)
    assert store.load(result/"solution.json")["manual"]["indices"]==[]
    assert store.load(result/"run.json")["parent"]=="v001"
    with pytest.raises(ValueError):
        workflow.revise(root,rows,None,version="v002",scene_fn=fake_scene)

