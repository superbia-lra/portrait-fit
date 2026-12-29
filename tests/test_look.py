"""The appearance stage has no dependence on real people's photos in this suite."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from portrait_fit import (cli, look, look_input as src, look_marks, look_model, look_sample,
                          look_skin, look_strands, store, workflow)
from portrait_fit.camera import project
from portrait_fit.head import load_head
from test_detail import fixture
from test_scene import BLENDER

HEAD=load_head()


def example(tmp, angles=(0,26)):
    rows,beta,views=fixture(HEAD,np.zeros_like(HEAD.L),angles)
    for i,row in enumerate(rows):
        path=tmp/f"隐私 # 选图 {i}.png"
        Image.new("RGB",(1000,1000), (184+i*23,127,89)).save(path)
        row.update(path=str(path),sha256=store.digest(path))
    return rows,beta,views


def make_project(tmp):
    rows,beta,views=example(tmp)
    root=tmp/"人物"
    store.initialize(root)
    folder=store.begin(root)
    store.save(folder/"observations.json",workflow._local(root,rows))
    sol=dict(beta=beta.tolist(),views=views,method="joint",diagnostics={},converged=True)
    store.save(folder/"solution.json",sol)
    np.savez(folder/"fit.npz",fingerprint=HEAD.fingerprint,beta=beta,model_cm=HEAD.deform(beta))
    store.save(folder/"reopen.json",dict(ok=True,run_id=store.load(folder/"run.json")["run_id"]))
    # Original Blender files are intentionally invalid. The appearance process must not open them.
    (folder/"head.blend").write_bytes(b"do not open")
    store.checkpoint(folder,"review",["reopen.json","observations.json","solution.json","head.blend","fit.npz"])
    store.finish(folder,recommend=True)
    return root,folder,rows


def test_parser_does_not_treat_check_as_colour_source(tmp_path):
    args=cli._parse(["look","--project","P","--anchor","P01","--views","all","--out","Q"])
    assert args.style=="auto" and args.stubble==0. and args.device=="auto"
    rows,beta,views=example(tmp_path)
    ops=src._sources(views,rows)
    assert src.select(ops,None,["P02"])[0]==[ops[1]]
    assert src.select(ops,None,None)[0][0] is ops[0]
    assert src.select(ops,"P01",["P02"])[0][0] is ops[0]
    with pytest.raises(ValueError,match="建模照"):
        src.select(ops,"C01",None)
    for keys in (["P01","P01"],["C01"],["all","P01"]):
        with pytest.raises(ValueError,match="机位"):
            src.select(ops,None,keys)
    with pytest.raises(ValueError, match="编号"):
        src._checked(tmp_path,tmp_path,"../c123456789abc", HEAD,{},{})


def test_camera_crop_preserves_original_projection_and_does_not_change_input(tmp_path):
    rows,beta,views=example(tmp_path)
    original=deepcopy(views)
    for v in views:
        k,crop=src.frame(v,1279)
        before=project(HEAD.V,v["K"],v["R"],v["t"])
        after=project(HEAD.V,k,v["R"],v["t"])
        np.testing.assert_allclose((before+.5-crop[:2])/crop[2],(after+.5)/1279,atol=1e-11)
        g=look_marks.traces(HEAD,HEAD.V,v,rows[v["index"]],crop)
        assert len(g["lines"])>=5
        for a,b in g["distances"].values():
            assert a==pytest.approx(b,abs=.01)
        assert all(len(pair[0])>=2 for _,pair in g["lines"])
    assert original==views


def test_no_straight_guide_across_shadow_and_no_off_frame_hair_edges():
    x=list(range(9))
    assert list(look_marks._segments(x,lambda j:j not in [2,4,8],lambda j:j))==[[0,1],[5,6,7]]
    assert look_marks.hair_trace(SimpleNamespace(masks=None),[0.,0.,1000.])==[]
    mask=np.zeros((380,380,6),"f")
    mask[:160,:196,1]=1.
    s=SimpleNamespace(masks=mask,axes=np.diag([20.,-20.]),origin=[500.,500.],
                      scale=20.,rgb=np.zeros((1000,1000,3),"u1"))
    guides=look_marks.hair_trace(s,[0.,0.,1000.])
    assert guides and all(np.all(np.asarray(seg)>.125) for seg in guides)


def test_staging_has_no_photos_and_is_reproducible(tmp_path):
    root,f,rows=make_project(tmp_path)
    before={p:store.digest(p) for p in root.rglob("*") if p.is_file()}
    cfg=dict(anchor="P01",views=["P02"],resolution=360,samples=4,style="crop")
    meta,maps,pub,originals,proof=src.prepare(root,f,tmp_path/"target",None,**cfg)
    assert not pub["segmented"] and pub["hair"]["style"]=="crop"
    assert "隐私" not in json.dumps(meta,ensure_ascii=False)
    assert all(k not in meta for k in ("path","xy","sha256","pixel_hash"))
    assert [s["role"] for s in pub["views"]]==["anchor","fit"]
    assert all("weights" not in v and "xy" not in v for v in meta["views"])
    assert "%23" in pub["views"][0]["source"]
    assert maps["rgb"].shape==(1024,1024,3) and maps["gate"].min()==0.
    assert maps["cavity"].max()==1.
    for key in ("rgb","data","gate","cavity"):
        assert np.isfinite(maps[key]).all() and np.min(maps[key])>=0.
    np.testing.assert_allclose(maps["pos_P01"],HEAD.V)
    np.testing.assert_allclose(maps["pos_P02"],HEAD.V)
    assert not meta["color"]["eye_bake"]
    assert before=={p:store.digest(p) for p in root.rglob("*") if p.is_file()}
    assert len(originals)==2 and proof[f/"run.json"]==store.digest(f/"run.json")
    Path(rows[0]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError,match="取色原件"):
        src.prepare(root,f,tmp_path/"target",None,**cfg)


@pytest.mark.parametrize("style",look_sample.STYLES[1:])
def test_hair_geometry_is_finite_deterministic_and_optional(style):
    rng=np.random.default_rng(857)
    grid=look_sample.scalp(HEAD.V,HEAD.F)
    p=dict(style=style,part=-.1,hair_y=7.3)
    def create():
        return list(look_strands.groom(grid,p,density=.008))
    strands=create()
    assert bool(strands)==(style!="none")
    for (k,(x,r)),(other,(y,t)) in zip(strands,create(),strict=True):
        assert k==other and x.shape==(*r.shape,3)
        assert np.array_equal(x,y) and np.array_equal(r,t)
        assert np.isfinite(x).all() and np.max(abs(x))<75
        assert r.min()>0 and (r[:,0]>=r[:,-1]).all()
    assert look_strands.stubble(HEAD.V,HEAD.F,rng,.4)[0].shape[0]>100


def test_optional_model_offline_or_pinned(tmp_path,monkeypatch):
    def no_network(*args,**kwargs):
        pytest.fail("network accessed")
    monkeypatch.setattr(look_model,"urlopen",no_network)
    assert look_sample.segment(None,tmp_path/"absent") is None
    with pytest.raises(FileNotFoundError):
        look_model.prepare(tmp_path,offline=True)
    with pytest.raises(FileNotFoundError):
        look_model.prepare(tmp_path,check=True)
    sample=tmp_path/"test"
    sample.write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="摘要"):
        look_model.prepare(tmp_path,sample)
    assert not (tmp_path/"assets").exists()
    monkeypatch.setattr(look_model,"MODEL_SHA",store.digest(sample))
    dst=look_model.prepare(tmp_path,sample,offline=True)
    assert dst.read_bytes()==sample.read_bytes()
    dst.write_bytes(b"change")
    with pytest.raises(ValueError,match="摘要"):
        look_model.prepare(tmp_path,sample)
    assert dst.read_bytes()==b"change"


def test_no_overwrite_input_mutations_or_partial_release(tmp_path,monkeypatch):
    root,f,rows=make_project(tmp_path)
    out=tmp_path/"external"
    with pytest.raises(ValueError,match="独立目录"):
        look.create(root,root/"inside","unused",tmp_path)
    for opt in [dict(samples=0),dict(part=float("nan")),dict(stubble=2.),dict(lashes=.1),
                dict(resolution=3450),dict(device="network")]:
        with pytest.raises(ValueError,match="设置"):
            look.create(root,out,"unused",tmp_path,**opt)
    def fail(*args):
        raise RuntimeError("example")
    monkeypatch.setattr(look,"_run",fail)
    with pytest.raises(RuntimeError,match="example"):
        look.create(root,out,"unused",tmp_path,anchor="P01",views=["P01"])
    assert not out.exists() and not list(tmp_path.glob(".look-*"))
    assert store.version(root)==f
    out.mkdir()
    with pytest.raises(ValueError,match="独立目录"):
        look.create(root,out,"unused",tmp_path)


def test_reference_payload_cannot_end_the_script(tmp_path):
    path=tmp_path/"test.html"
    look.page(path,[dict(title="</script><script>alert(1)</script>")])
    raw=path.read_text(encoding="utf8")
    assert "</script><script>alert(1)" not in raw
    assert "__DATA__" not in raw and "innerHTML" not in raw
    assert "eval(" not in raw and "fetch(" not in raw


@pytest.mark.skipif(not BLENDER.is_file(),reason="Blender unavailable")
def test_true_offline_blender_appearance_with_no_model_or_original_blend(tmp_path):
    root,folder,rows=make_project(tmp_path)
    out=tmp_path/"彩色"
    info=look.create(root,out,BLENDER,tmp_path,anchor="P01",views=["P01"],resolution=256,
                     samples=4,style="crop",stubble=.16,device="cpu",timeout=360.)
    assert not info["segmented"] and info["stills"]==5
    report=store.load(out/"verified.json")
    assert report["packed"]==2 and report["model"]==store.digest(out/"look.blend")
    assert report["checks"]["P01"]["curves"]["hair"]>10000
    assert report["checks"]["P01"]["curves"]["beard"]>0
    assert len(set(report["renders"].values()))==5
    assert store.version(root)==folder and (folder/"head.blend").read_bytes()==b"do not open"
    assert not list(out.glob("*.npz")) and (out/"index.html").is_file()
