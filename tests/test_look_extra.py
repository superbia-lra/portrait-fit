"""Test evidence handling, reproducible strand attachment and frozen comparison boundaries."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

import start
from portrait_fit import (link_score, look_beard, look_input as src, look_marks, look_sample,
                          look_skin, look_strands, look_whiskers, store, workflow)
from test_look import HEAD, example, make_project


def test_select_rejects_empty_explicit_anchor_and_incomplete_camera(tmp_path):
    rows,_,views=example(tmp_path)
    candidates=src._sources(views,rows)
    with pytest.raises(ValueError,match="取色"):
        src.select(candidates,"",None)
    assert src._alternate(candidates[0],candidates)==[candidates[1]]
    rows[0]["xy"]=[]
    assert src.select(candidates,None,None)[0][0] is candidates[1]


def test_check_replays_matching_version_and_never_reuses_contaminated_shot(tmp_path,monkeypatch):
    root,folder,rows=make_project(tmp_path)
    code="c13579abcdef0"
    path=root/"checks"/code
    (path/"review").mkdir(parents=True)
    store.save(path/"observations.json",workflow._local(root,rows))
    metrics=path/"review/expression-metrics.json"
    page=path/"review/linkage.html"
    page.write_text("ok")
    store.save(metrics,dict(n=1))
    freeze=dict(check_id=code,project_id=store.state(root)["project_id"],
                versions={folder.name:store.digest(folder/"run.json")},
                observations=store.digest(path/"observations.json"),
                sources=[dict(kind="fresh"),dict(kind="fresh")],
                protocol=dict(algorithm=workflow._solver_signature()))
    def seal():
        store.save(path/"freeze.json",freeze)
        store.save(path/"result.json",dict(check_id=code,versions=[folder.name],
            freeze=store.digest(path/"freeze.json"),expression_metrics=store.digest(metrics),
            linkage_review=store.digest(page)))
    seal()
    def replay(*args):
        return src._checked(root,folder,code,HEAD,{"linkage":{}},{})
    monkeypatch.setattr(link_score,"evaluate",lambda *args:({"views":[{"index":1}]},{"n":1}))
    got=replay()
    assert [x.code for x in got]==["C02"] and got[0].row["path"]==rows[1]["path"]
    freeze["sources"][1]["kind"]="same_session"
    seal()
    with pytest.raises(ValueError,match="新拍摄组"):
        replay()
    freeze["sources"][1]["kind"]="fresh"
    seal()
    store.save(metrics,dict(n=2))
    with pytest.raises(ValueError,match="检查记录"):
        replay()
    seal()
    with pytest.raises(ValueError,match="检查记录"):
        replay()
    store.save(metrics,dict(n=1))
    freeze["versions"][folder.name]="0"*64
    seal()
    with pytest.raises(ValueError,match="检查记录"):
        replay()


@pytest.mark.parametrize("style",["moustache","goatee","short","full"])
def test_facial_hairs_remain_attached_in_rest_and_moving_frames(style):
    support=np.ones(len(HEAD.V))
    roots=look_whiskers.anchors(HEAD.V,HEAD.F,src._LIP_BORDERS,support,style)
    ids,bary,part,lip=roots
    assert ids.shape==bary.shape and ids.shape[1]==3 and len(part)>2000
    assert np.all(bary>=0) and np.allclose(bary.sum(axis=1),1.)
    if style=="moustache":
        assert np.all(part==0)
    if style=="goatee":
        assert 3 not in set(part)
    for a,b in zip(roots,look_whiskers.anchors(HEAD.V,HEAD.F,src._LIP_BORDERS,support,style),strict=True):
        np.testing.assert_array_equal(a,b)
    for pos in (HEAD.V,HEAD.V+np.array([.1,.1,0.])*np.sin(HEAD.V)):
        pts,radii=dict(look_whiskers.grow(pos,roots,style,0.))[False]
        surface=np.einsum("ij,ijk->ik",bary,pos[ids])
        assert pts.shape[0]==len(ids) and np.allclose(np.linalg.norm(pts[:,0]-surface,axis=1),.018,atol=1e-5)
        assert np.isfinite(pts).all() and np.all(radii[:,-1]<radii[:,0])
        upper=part==0
        assert np.all(pts[upper,-1,1]>=surface[upper,1]-np.maximum(lip[upper],.028)-1.e-5)
    assert set(dict(look_whiskers.grow(HEAD.V,roots,style,.2)))=={True,False}


def test_beard_decision_needs_both_texture_and_occlusion_support(monkeypatch):
    def data(upper,chin,sides,grain):
        return {key:dict(dark=d,grain=grain,high=1.,color=[61,52,34])
                for key,d in zip(("upper","chin","left","right"),(upper,chin,sides,sides))}
    baseline=dict(hair=[72.,54.,41.])
    def decide(z,yaw=5,**values):
        monkeypatch.setattr(look_beard,"evidence",lambda *args:z)
        return look_beard.choose(None,baseline,yaw,**values)["style"]
    strong=data(.76,.71,.41,.07)
    assert decide({})=="none"
    assert decide(strong)=="full"
    assert decide(strong,42)=="none"
    assert decide(data(.76,.71,.41,.005))=="none"
    assert decide(data(.76,.71,.06,.07))=="goatee"
    assert decide(data(.76,.11,.06,.07))=="moustache"
    assert decide(strong,stubble=.55)=="stubble"
    assert decide(strong,requested="none")=="none"
    with pytest.raises(ValueError):
        decide(strong,requested="full",stubble=.55)
    rng=np.random.default_rng(24)
    assert look_strands.stubble(HEAD.V,HEAD.F,rng,0.) is None
    assert look_strands.stubble(HEAD.V,HEAD.F,rng,.0001)[0].shape[0]==1


def test_no_fabricated_crease_from_flat_or_weak_evidence():
    x,y=look_skin._grid(512)
    unit=512/look_skin.SPAN
    mask=np.ones_like(x)
    flat=mask*151.
    line=(flat-42.*np.exp(-((y+.85)/.079)**2)).astype("f")
    def pick(image,weight=mask,scale=40.,angle=4.):
        return look_skin.relief(image,weight,x,y,unit,scale,angle)
    for res in (pick(flat),pick(line,mask*0.),pick(line,scale=8.),pick(line,angle=42.)):
        assert np.max(np.abs(res))==0.
    band=pick(line)
    assert band.min()<-.12 and band.min()>=-.46-1.e-6 and band.max()<=.38+1.e-6


def test_fringe_detects_signed_offset_and_refuses_crop_or_missing_mask(monkeypatch):
    s=SimpleNamespace(masks=np.zeros((380,380,6),np.float32),axes=np.diag([10.,-10.]),
                      scale=10.,origin=np.array([190.,150.]),rgb=np.zeros((380,380,3),np.uint8))
    s.masks[:81,:,1]=1.
    assert look_marks.central_fringe(s)==7.
    monkeypatch.setattr(look_sample,"face_axes",lambda row:(s.origin,s.axes,s.scale))
    monkeypatch.setattr(look_sample,"segment",lambda *args:s.masks.copy())
    guides=dict(hair=[[]],fringe_level=6.)
    look_marks.rendered_hair(s.rgb,{},[0.,0.,380.],None,guides)
    assert guides["fringe_delta_px"]==10. and guides["render_hair"]
    s.rgb=s.rgb[:55,:55]
    assert look_marks.central_fringe(s) is None
    s.masks=None
    assert look_marks.central_fringe(s) is None


def test_grey_hair_requires_mixed_neutral_colours_in_both_zones():
    y,x=np.mgrid[0:380,0:380]
    zone=SimpleNamespace(x=x*.1-19.,y=15.-y*.1,masks=np.ones((380,380,6),np.float32))
    ok=np.ones_like(x,dtype=bool)
    rgb=np.full((380,380,3),66.,np.float32)
    assert look_sample.neutral_lights(zone,rgb,ok)==0
    rgb[::2]=[197.,150.,66.]
    assert look_sample.neutral_lights(zone,rgb,ok)==0
    rgb[::2]=[150.,145.,140.]
    assert 0<look_sample.neutral_lights(zone,rgb,ok)<=.42
    assert look_sample.neutral_lights(zone,rgb,ok&(np.abs(zone.x)<4.9))==0


def test_start_checks_own_outputs_ignores_arbitrary_paths_and_recovers(tmp_path,monkeypatch):
    folder=tmp_path/"person"
    folder.mkdir()
    target=tmp_path/"person-look"
    def pretend(cmd,**kw):
        assert cmd[-1]==str(target)
        target.mkdir()
        for f in ("look.blend","index.html","verified.json"):
            (target/f).write_text("ok")
        return SimpleNamespace(returncode=0,stdout=json.dumps(dict(ok=True,review="invalid.html")))
    monkeypatch.setattr(start.subprocess,"run",pretend)
    assert start.exterior(tmp_path,folder,Path("v001"))==target/"index.html"
    assert start.exterior(tmp_path,folder,Path("v001")) is None
    def fail(*args,**kwargs):
        raise OSError("unavailable")
    monkeypatch.setattr(start.subprocess,"run",fail)
    assert start.exterior(tmp_path,tmp_path/"another",Path("v001")) is None


def make_new_look(tmp):
    from PIL import Image
    root,folder,rows=make_project(tmp)
    out=tmp/"自查 #1"
    _,_,data,_,_=src.prepare(root,folder,out,None,resolution=256,anchor="P01",views=["P01"])
    out.mkdir()
    (out/"look.blend").write_bytes(b"test snapshot")
    shots={}
    for i,name in enumerate(data["views"][0]["images"].values(),1):
        frame=out/name
        Image.new("RGB",(256,256),(i*27,50,100)).save(frame)
        shots[frame.stem]=store.digest(frame)
    checks={"P01":dict(vertices=len(HEAD.V),delta_cm=0.,pixel_error=.0002,
                      curves=dict(hair=0,brows=0,lashes=404,beard=0),teeth=False)}
    data.update(verified=checks,packed=2,blender="test",backend="CPU")
    store.save(out/"appearance.json",data)
    store.save(out/"verified.json",dict(checks=checks,packed=2,renders=shots,model=store.digest(out/"look.blend")))
    return root,out,rows


def test_checked_page_has_only_verified_local_links_and_can_compare_previous(tmp_path,monkeypatch):
    import shutil
    from portrait_fit import look,look_review
    root,after,rows=make_new_look(tmp_path)
    before=tmp_path/"上次"
    shutil.copytree(after,before)
    def dont_render(*a,**kw):
        pytest.fail("unexpected render")
    monkeypatch.setattr(look,"_run",dont_render)
    # The index, stored source URL and external fields cannot provide the new links.
    altered=store.load(after/"appearance.json")
    altered.update(blend="https://invalid.test/bad",previous_blend="https://invalid.test/other")
    altered["views"][0].update(source="https://invalid.test/x",ledger="https://invalid.test/y")
    store.save(after/"appearance.json",altered)
    out=tmp_path/"查看"
    a=look_review.rebuild(root,after,out,before=before)
    assert a["paired"]==1 and a["views"]==["P01"]
    html=(out/"index.html").read_text("utf8")
    assert 'invalid.test' not in html and 'P01-full.png' in html and '%23' in html
    assert '"start_previous":true' in html
    assert [f.name for f in out.iterdir()]==['index.html']
    with pytest.raises(ValueError):
        look_review.rebuild(root,after,out)
    with pytest.raises(ValueError):
        look_review.rebuild(root,after,out.parent/"repeat",before=after)
    with pytest.raises(ValueError,match="独立目录"):
        look_review.rebuild(root,after,before/"oops",before=before)
    with pytest.raises(ValueError,match="记录不一致"):
        look_review.rebuild(root,after,tmp_path/"wrong",version="v002")
    Path(rows[0]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError,match="原照"):
        look_review.rebuild(root,after,tmp_path/"changed")
    assert not (tmp_path/"changed").exists()


def test_checked_review_rejects_bad_frame_snapshot_or_null_hash(tmp_path):
    from portrait_fit import look_review
    root,folder,rows=make_new_look(tmp_path)
    destination=tmp_path/"bad"
    for name in ("look.blend","P01-full.png"):
        f=folder/name
        save=f.read_bytes()
        f.write_bytes(b"bad")
        with pytest.raises(ValueError,match="记录不一致"):
            look_review.rebuild(root,folder,destination)
        assert not destination.exists()
        f.write_bytes(save)
    data=store.load(folder/"verified.json")
    data["model"]=None
    store.save(folder/"verified.json",data)
    with pytest.raises(ValueError,match="记录不一致"):
        look_review.rebuild(root,folder,destination)


def test_pair_cannot_match_different_sessions_by_number_alone():
    from portrait_fit import look_review
    from copy import deepcopy
    one=dict(code='C01',role="check",source_sha256="a",width=1200,height=1280,mirror=False,
             crop=[50.,30.,1000.],images=dict(full="a.png"),guides={})
    d=dict(run="r1",version="v001",views=[one],check_id="c1",anchor="P01",
           blend="look.blend",hair=dict(style="parted"))
    for key,value in (("run","r2"),("version","v002"),("check_id","c2")):
        with pytest.raises(ValueError,match="相同"):
            look_review.pair(deepcopy(d),dict(d,**{key:value}))
    for key,value in (("mirror",True),("crop",[50.,61.,1000.]),("source_sha256","b")):
        old=deepcopy(d)
        old["views"][0][key]=value
        with pytest.raises(ValueError,match="相同"):
            look_review.pair(deepcopy(d),old)
    assert look_review.pair(d,deepcopy(d))==1
    assert one["previous"]=="a.png"


def test_swatches_use_only_shared_support_and_never_cross_from_hair_to_skin():
    y,x=np.mgrid[0:380,0:380]
    ref=np.full((380,380,3),[130,75,49],np.uint8)
    out=np.full_like(ref,[169,91,67])
    src_mask=np.zeros((380,380,6),np.float32)
    rend_mask=np.zeros_like(src_mask)
    for mask in (src_mask,rend_mask):
        mask[y>154,3]=1.
        mask[y<82,1]=1.
    # Non-overlap must not change cheek readings or be presented as a safe colour.
    rend_mask[:,190:,3]=0.
    ref[:,190:]=255
    got=look_marks.shared_colors(ref,out,src_mask,rend_mask)
    assert set(got)=={"left","hair"}
    assert got["left"]["rgb"]==[[130,75,49],[169,91,67]]
    assert got["left"]["n"]>=91
    assert look_marks.shared_colors(ref,out,None,rend_mask)=={}
    assert look_marks.shared_colors(ref,out,src_mask,rend_mask*0.)=={}


def test_comparison_cannot_resample_other_views(tmp_path):
    from portrait_fit import look
    row={"sha256":"foo"}
    for code,role,sha in (("C01","check","foo"),("P02","fit","foo"),("P01","anchor","bar")):
        with pytest.raises(ValueError,match="取色照"):
            look.compare_anchor(tmp_path,dict(code=code,role=role,source_sha256=sha),row,None,"crop")


def test_unsegmented_or_bad_reference_cannot_auto_enable_silver_roots():
    x=np.zeros((380,380),"f")
    sam=SimpleNamespace(x=x,y=x,masks=None)
    assert look_sample.neutral_lights(sam,None,None)==0.
    stats=dict(hair_n=2000,hair=[100.,89.,86.],features=dict(lower=5.,ears=4.,hairline=6.5,
               line=[6.5]*13),neutral_lights=.41,segmented=True)
    assert look_sample.choose_hair(stats,"coils")["salt"]==.41
    assert look_sample.choose_hair(stats,"parted")["salt"]==0.


@pytest.mark.parametrize("value",["measures","markers","yaw","aim"])
def test_review_reconstructs_marker_positions_from_approved_pose(tmp_path,value):
    from portrait_fit import look_review
    root,folder,_=make_new_look(tmp_path)
    data=store.load(folder/"appearance.json")
    view=data["views"][0]
    if value=="measures":
        view["guides"]["distances"]["nose_width"]=[123,123]
    elif value=="markers":
        view["guides"]["lines"][0][1][0][1][0]+=.01
    elif value=="aim":
        view["focus"]["eyes"]=[0.,0.]
    else:
        view["yaw"]+=.25
    store.save(folder/"appearance.json",data)
    with pytest.raises(ValueError,match="记录不一致"):
        look_review.rebuild(root,folder,tmp_path/"bad-markers")
    assert not (tmp_path/"bad-markers").exists()
