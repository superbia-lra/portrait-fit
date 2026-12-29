"""Keep the optional lighting comparison tied to the approved source."""
import shutil
from time import monotonic

import numpy as np
import pytest

from portrait_fit import look,look_light,look_review,store
from test_look_extra import make_new_look


def colors():
    return dict(left=dict(rgb=[[100,90,75],[92,80,60]],n=200),
                right=dict(rgb=[[128,96,65],[96,80,80]],n=191),
                hair=dict(rgb=[[50,30,25],[32,28,20]],n=92))


def test_only_both_cheeks_can_estimate():
    assert look_light.estimate({}) is None
    assert look_light.estimate({"left":{},"hair":{}}) is None
    c=colors()
    del c['hair']
    params=look_light.estimate(c)
    assert params['crown']==0.
    for v in c.values():v['rgb'][1]=v['rgb'][0]
    assert look_light.estimate(c)==dict(ev=0.,tint=[1.,1.,1.],balance=0.,crown=0.)


@pytest.mark.parametrize("bad",[-2,256,np.inf,np.nan])
def test_refuse_invalid_input_values(bad):
    c=colors()
    c['right']['rgb'][1][2]=bad
    with pytest.raises(ValueError,match="取样"):
        look_light.estimate(c)


def test_limits_no_gain_explosion_or_invalid_lamp_color():
    c=colors()
    for key in c:
        c[key]["rgb"]=[[255,255,255],[0,0,0]]
    params=look_light.estimate(c)
    assert params["ev"]==1.32 and params["crown"]==4.
    c["right"]["rgb"].reverse()
    assert look_light.estimate(c)["balance"]==.86
    c["left"]["rgb"]=[[0,0,255],[255,255,0]]
    params=look_light.estimate(c)
    assert params["ev"]==-1.15 and min(params["tint"])>=.78 and max(params["tint"])<=1.27


def test_study_never_uses_check_photo_or_overwrites(tmp_path,monkeypatch):
    def fail(*args):
        pytest.fail("unexpected render")
    monkeypatch.setattr(look,"_run",fail)
    src=tmp_path/"a.blend"
    src.write_bytes(b"base")
    dst=tmp_path/"lighting"
    def run(code,role,grid=None,swatches=None):
        return look_light.study(src,dst,dict(model="other"),
            dict(code=code,role=role,guides=dict(swatches=swatches or {})),
            grid,"blender","cpu",monotonic()+60.,256)
    for code,role in [("C01","anchor"),("P02","fit"),("C01","check")]:
        with pytest.raises(ValueError,match="取色照"):
            run(code,role)
    assert run("P01","anchor") is None
    with pytest.raises(ValueError,match="改变"):
        run("P01","anchor",{"cells":1},colors())
    assert not dst.exists()
    dst.mkdir()
    with pytest.raises(ValueError,match="新目录"):
        run("P01","anchor")


def lighting_fixture(tmp):
    root,folder,_=make_new_look(tmp)
    dest=folder/"lighting"
    dest.mkdir()
    data=store.load(folder/"appearance.json")
    data["segmented"]=True
    data["views"][0].update(light="lighting/light.png")
    data["views"][0]["guides"].update(swatches=colors())
    data.update(light_blend="lighting/light.blend")
    shutil.copyfile(folder/"P01-full.png",dest/"light.png")
    (dest/"light.blend").write_bytes(b"lights 2")
    rec=dict(base=store.digest(folder/"look.blend"),image=store.digest(dest/"light.png"),
        model=store.digest(dest/"light.blend"),settings=look_light.estimate(colors()),
        geometry_before="stable",geometry_after="stable",linked=False,code="P01")
    store.save(dest/"verified.json",rec)
    study=dict(code="P01",parameters=rec["settings"],receipt=store.digest(dest/"verified.json"),
               linked=False,values=colors())
    store.save(dest/"study.json",study)
    data.update(study=study)
    store.save(folder/"appearance.json",data)
    return root,folder,dest


def test_rebuild_study_without_blender_and_detect_all_changed_files(tmp_path,monkeypatch):
    root,folder,dest=lighting_fixture(tmp_path)
    def fail(*args):
        pytest.fail("unexpected render")
    monkeypatch.setattr(look,"_run",fail)
    out=tmp_path/"verified"
    look_review.rebuild(root,folder,out)
    html=(out/"index.html").read_text("utf8")
    assert "lighting/light.png" in html and "lighting/light.blend" in html
    for file in dest.iterdir():
        old=file.read_bytes()
        file.write_bytes(b'{}')
        with pytest.raises(ValueError):
            look_review.rebuild(root,folder,tmp_path/"fail")
        assert not (tmp_path/"fail").exists()
        file.write_bytes(old)


@pytest.mark.parametrize("mistake",["origin","count","code","model","geometry","settings","remote"])
def test_recheck_study_enforces_source_geometry_and_fixed_masks(tmp_path,mistake):
    root,folder,dest=lighting_fixture(tmp_path)
    data=store.load(folder/"appearance.json")
    rec=store.load(dest/"verified.json")
    study=data["study"]
    if mistake=="origin":study["values"]["right"]["rgb"][0][0]+=1
    if mistake=="count":study["values"]["left"]["n"]-=1
    if mistake=="code":study["code"]=rec["code"]="C01"
    if mistake=="model":rec["base"]="wrong"
    if mistake=="geometry":rec["geometry_after"]="new geometry"
    if mistake=="settings":study["parameters"]["ev"]=rec["settings"]["ev"]=30.
    if mistake=="remote":data["views"][0]["light"]="https://invalid.test/frame.png"
    store.save(dest/"verified.json",rec)
    study["receipt"]=store.digest(dest/"verified.json")
    store.save(dest/"study.json",study)
    store.save(folder/"appearance.json",data)
    with pytest.raises(ValueError,match="记录不一致"):
        look_review.rebuild(root,folder,tmp_path/"bad")
    assert not (tmp_path/"bad").exists()
