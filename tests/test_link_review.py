"""Photograph-free checks of the four-region comparison and local blind votes."""
from copy import deepcopy
from hashlib import sha256
import json
import re
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest

from portrait_fit import link_review as review
from portrait_fit import linkage, link_map, manual, mimic, motion
from portrait_fit.camera import project
from portrait_fit.review import _frame
from test_review import demo, H


def case(tmp_path):
    view, row = demo(tmp_path)
    row["transform"]["mirror"] = True
    view["expression"][1] = .18
    view["gaze"] = [[0., 0., 1.], [0., 0., 1.]]
    view["pose"] = dict(schema="view-1", topology=H.fingerprint, indices=[44], offsets=[[0., .02, 0.]])
    view["motion"] = dict(schema="motion-1", topology=H.fingerprint, indices=[474], offsets=[[0., .01, 0.]])
    fields = {
        "mouth": dict(indices=[474], offsets=[[0., .024, 0.]]),
        "cheek": dict(indices=[892, 1560], offsets=[[0., .01, .035], [0., .008, .01]]),
        "fold": dict(indices=[1560], offsets=[[.024, 0., .01]]),
        "eyes": dict(indices=[44, 47], offsets=[[0., .025, 0.], [0., .02, 0.]]),
    }
    view["linkage"] = dict(schema="linkage-1", topology=H.fingerprint, parts=fields)
    regions = {k: dict(reason="applied", applied=True, peak_mm=.25) for k in fields}
    report = dict(index=0, reason="applied", regions=regions, prior_used=True, internal="PRIVATE",
                  joint_edges=[["lower.L", "malar.L"], ["lower.R", "malar.R"], ["alar.R", "rise.R"]])
    regions["mouth"]["curve"] = dict(mode="visible_arc", gap_before_px=2.1, detail="PRIVATE")
    result = dict(method="manual", manual=dict(indices=[892], offsets=[[-.001, 0., .015]]),
                  beta=[0.] * len(H.dV), views=[view],
                  linkage=dict(schema="linkage-1", applied=True, views=[report]))
    folder = tmp_path / "review"
    folder.mkdir()
    (folder / "index.html").write_text("original", encoding="utf8")
    return dict(folder=folder, head=H, result=result, rows=[row], credit="署名</script><img>&")


def read(folder):
    page = (folder / "linkage.html").read_text(encoding="utf8")
    match = re.search('id="dataset">(.*?)</script>', page, flags=re.S)
    assert match and page == review.SKIN.read_text(encoding="utf8").replace("__LINKAGE_DATA__", match[1])
    assert "PRIVATE" not in page and "offsets" not in page and "署名</script>" not in page
    assert "connect-src 'none'" in page and "img-src file:;" in page
    assert not re.search(r"\.innerHTML|localStorage|sessionStorage|fetch\(|XMLHttpRequest", page)
    assert (folder / "index.html").read_text(encoding="utf8") == "original"
    return json.loads(match[1])


def test_composes_manual_old_snapshot_and_individual_parts_once(tmp_path, monkeypatch):
    args = case(tmp_path)
    original = deepcopy(args["result"])
    view = args["result"]["views"][0]
    base = manual.overlay(H, original)
    beta = original["beta"]
    crop = _frame(base, beta, view)
    prior = base.V + mimic.offset(base, view) + motion.offset(base, view)
    fields = linkage.components(base, view)
    calls = {}
    args["guide"] = object()

    def follow(head, b, camera, guide):
        assert guide is args["guide"] and camera is view
        np.testing.assert_array_equal(head.V, base.V)
        return guide

    def paint(h, b, camera, frame, size, **options):
        assert b == beta and crop == frame and size == review.SIZE
        assert set(camera) == {"K", "R", "t", "expression"}
        assert all(camera[k] is view[k] for k in camera)
        assert options == dict(brows=args["guide"], gaze=view["gaze"])
        calls[str(len(calls))] = h.V.copy()
        return str(len(calls) - 1).encode()

    maps = []

    def displacement(h, b, camera, frame, size, delta):
        assert b == beta and frame == crop and size == review.SIZE
        assert set(camera) == {"K", "R", "t", "expression", "gaze", "brows"}
        assert camera["brows"] is args["guide"]
        assert all(camera[k] is view[k] for k in camera if k != "brows")
        np.testing.assert_array_equal(h.V, prior)
        np.testing.assert_allclose(delta, sum(fields.values()), atol=1.e-12)
        maps.append(delta)
        return b"one combined field"

    monkeypatch.setattr(review.accents, "follow", follow)
    monkeypatch.setattr(review, "render", paint)
    monkeypatch.setattr(link_map, "render_map", displacement)
    assert review.write(**args) == dict(views=1, changed_views=1, reference_views=1)
    assert args["result"] == original and len(calls) == 6
    page = read(args["folder"])
    assert page["credit"] == args["credit"]
    card, = page["cards"]
    assert set(card["readout"]) == {"mouth", "left", "right"}
    assert not card["estimated_contact"]
    assert len(maps) == 1 and card["estimated_aperture"]
    assert card["peak_mm"] == pytest.approx(10. * np.linalg.norm(maps[0], axis=1).max())
    digest = sha256(b"one combined field").hexdigest()[:16]
    assert card["displacement"] == f"linkage-map-001-{digest}.png"
    assert (args["folder"] / card["displacement"]).read_bytes() == b"one combined field"
    assert card["mirror"] and card["prior"] and "proof%2001.png" in card["ref"]
    assert card["joints"] == ["下睑与颧前（双侧）", "鼻翼与口角（单侧）"]
    assert page["context"] == "linkage_fit_photo_review"
    assert "建模" in page["header"] and "建模" in page["footer"]
    assert set(card["focus"]) == set(card["regions"]) == set(fields)

    def actual(name):
        return calls[(args["folder"] / name).read_text()]

    old, new = card["snapshot"]
    np.testing.assert_array_equal(actual(old), prior)
    np.testing.assert_allclose(actual(new), prior + sum(fields.values()), atol=1.e-12)
    for k, delta in fields.items():
        item = card["regions"][k]
        np.testing.assert_array_equal(actual(item["image"]), prior + delta)
        assert item["peak_mm"] == pytest.approx(10. * np.linalg.norm(delta, axis=1).max())
        x, y, w, h = card["focus"][k]
        assert min(x, y) >= 0 and w == h and max(x+w, y+h) <= 1.000001
        ids = np.isin(H.ids, review.FOCUS[k])
        for field in (np.zeros_like(delta), delta, sum(fields.values())):
            verts = base.deform(beta, view["expression"]) + prior - base.V + field
            xy = project(H.anchors(verts)[ids], view["K"], view["R"], view["t"])
            uv = (xy + .5 - crop[:2]) / crop[2]
            assert np.all(uv >= [x, y]) and np.all(uv <= [x+w, y+h])


def test_single_region_skips_missing_photo_and_noncontiguous_ids(tmp_path, monkeypatch):
    args = case(tmp_path)
    result = args["result"]
    view = result["views"][0]
    report = result["linkage"]["views"][0]
    view["index"] = report["index"] = 2
    parts = view["linkage"]["parts"]
    view["linkage"]["parts"] = {"eyes": parts["eyes"]}
    for k in ("cheek", "fold", "mouth"):
        report["regions"][k] = dict(reason="guard_rejected", applied=False, peak_mm=0.)
    empty = dict(view, index=0)
    del empty["linkage"]
    result["views"].append(empty)
    result["linkage"]["views"].append(dict(index=0, reason="edited", regions={}, prior_used=False))
    row = args["rows"][0]
    args["rows"] = [dict(row, sha256="bad"), {}, row]
    calls = []

    def paint(*a, **kw):
        calls.append(1)
        return bytes([len(calls)])

    monkeypatch.setattr(review, "render", paint)
    monkeypatch.setattr(link_map, "render_map", lambda *a: b"displacement")
    assert review.write(**args) == dict(views=2, changed_views=1, reference_views=1)
    first, last = read(args["folder"])["cards"]
    assert len(calls) == 3
    assert first["id"] == "P01" and first["ref"] is None and first["snapshot"][0] == first["snapshot"][1]
    assert all("手改" in r["reason"] for r in first["regions"].values())
    assert last["id"] == "P03" and last["snapshot"][1] == last["regions"]["eyes"]["image"]
    assert "安全检查" in last["regions"]["fold"]["reason"]
    assert last["regions"]["fold"]["image"] == last["snapshot"][0]
    assert first["joints"] == last["joints"] == [] and not first["prior"]
    assert last["displacement"].startswith("linkage-map-003-") and not last["estimated_aperture"]
    assert first["displacement"] is None and first["peak_mm"] == 0.


def test_contracting_the_lips_has_its_own_review_note(tmp_path, monkeypatch):
    args = case(tmp_path)
    regions = args["result"]["linkage"]["views"][0]["regions"]
    regions["mouth"]["curve"]["mode"] = "lip_contact"
    monkeypatch.setattr(review, "render", lambda *a, **kw: b"png")
    monkeypatch.setattr(link_map, "render_map", lambda *a: b"displacement")
    review.write(**args)
    card, = read(args["folder"])["cards"]
    assert card["estimated_contact"] and not card["estimated_aperture"]


def test_opposing_fields_cancel_without_map(tmp_path, monkeypatch):
    args = case(tmp_path)
    parts = args["result"]["views"][0]["linkage"]["parts"]
    parts.clear()
    parts.update(fold=dict(indices=[1560], offsets=[[.015, .004, 0.]]),
                 cheek=dict(indices=[1560], offsets=[[-.015, -.004, 0.]]))
    monkeypatch.setattr(review, "render", lambda *a, **kw: b"png")
    monkeypatch.setattr(link_map, "render_map", lambda *a: pytest.fail("zero total must not render"))
    review.write(**args)
    card, = read(args["folder"])["cards"]
    assert card["displacement"] is None and card["peak_mm"] == 0.
    assert not card["estimated_aperture"]
    assert not list(args["folder"].glob("linkage-map-*.png"))


def test_absent_layer_and_malformed_records(tmp_path, monkeypatch):
    args = case(tmp_path)
    result = args["result"]
    view = result["views"][0]
    view["linkage"]["topology"] = "wrong"
    with pytest.raises(ValueError):
        review.write(**args)
    assert not (args["folder"] / "linkage.html").exists()
    del result["linkage"], view["linkage"]
    monkeypatch.setattr(review, "render", lambda *a, **kw: b"png")
    assert review.write(**args)["changed_views"] == 0
    result["views"].append(view)
    with pytest.raises(ValueError):
        review.write(**args)
    result["views"] = []
    assert review.write(**args)["views"] == 0 and not read(args["folder"])["cards"]


def test_real_pngs_and_optional_browser_logic(tmp_path, monkeypatch):
    args = case(tmp_path)
    monkeypatch.setattr(review, "SIZE", 192)
    assert review.write(**args)["changed_views"] == 1
    folder = args["folder"]
    card, = read(folder)["cards"]
    images = list(folder.glob("linkage-*.png"))
    assert len(images) == 7 and len(list(folder.glob("linkage-map-*.png"))) == 1
    assert card["displacement"] not in card["snapshot"]
    assert card["displacement"] == "linkage-map-001-" + sha256(
        (folder / card["displacement"]).read_bytes()).hexdigest()[:16] + ".png"
    for file in images:
        with Image.open(file) as im:
            assert im.mode == "RGBA" and im.size == (192, 192)
            assert np.std(np.asarray(im)[:, :, 1]) > 15.
    assert card["snapshot"][0] != card["snapshot"][1]
    node = shutil.which("node")
    if node:
        subprocess.run([node, "-e", UI, str(folder / "linkage.html")], timeout=20, check=True)


def test_check_page_separates_header_footer_ballot_and_actions(tmp_path, monkeypatch):
    args = case(tmp_path)
    args["heldout"] = True
    monkeypatch.setattr(review, "render", lambda h, *a, **kw: h.V.tobytes())
    monkeypatch.setattr(link_map, "render_map", lambda *a: b"displacement")
    review.write(**args)
    data = read(args["folder"])
    assert data["context"] == "linkage_check_photo_review"
    assert all("补照" in data[k] for k in ("header", "reference", "footer"))
    assert "linkage_fit_photo_review" not in (args["folder"] / "linkage.html").read_text(encoding="utf8")
    if node := shutil.which("node"):
        subprocess.run([node, "-e", UI, str(args["folder"] / "linkage.html")], timeout=20, check=True)


UI = r"""
const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm");
const page=fs.readFileSync(process.argv[1],"utf8");
const doc=JSON.parse(page.split('id="dataset">')[1].split("</script>")[0]);
const script=new vm.Script(page.split("<script>")[1].split("</script>")[0]);
class El {
  constructor(tag){this.tagName=tag.toUpperCase();this.children=[];this.attrs={};this.style={}}
  append(...children){this.children.push(...children)}
  replaceChildren(...children){this.children=children}
  setAttribute(k,v){this.attrs[k]=String(v)}
  click(){if(!this.disabled)this.onclick?.()}
  focus(){}
}
function run(data,href="file:///D:/demo/linkage.html"){
  const ui={},requests=[];
  for(const [opening,tag,id] of page.matchAll(/<([a-z0-9]+)\b[^>]*?\sid="([a-zA-Z0-9]+)"[^>]*>/gi)){
    assert.ok(!ui[id]);ui[id]=new El(tag);ui[id].hidden=/\shidden\b/.test(opening);
  }
  ui.dataset.textContent=JSON.stringify(data);
  const document={body:new El("body"),getElementById:id=>ui[id],createElement:tag=>{
    const el=new El(tag);
    if(tag==="img")Object.defineProperty(el,"src",{get(){return this.url},set(u){requests.push(u);this.url=u}});
    return el;
  }};
  const window={location:new URL(href)};
  script.runInNewContext({window,document,URL});
  const image=k=>ui[k].children[0];
  const load=()=>["reference","left","right","overlay"].forEach(k=>image(k)?.onload());
  const key=key=>document.onkeydown({key,target:document.body,preventDefault(){}});
  return {ui,image,load,key,requests,document};
}
const c=doc.cards[0];
for(const href of ["https://example.org/page","file://host/share","file:////host/share"]){
  assert.deepEqual(run(doc,href).requests,[]);
}
for(const ref of ["//host/share","file://host/image","file:///%5c%5chost","https://example.org","data:bad"]){
  assert.deepEqual(run({cards:[{...c,ref,snapshot:[ref,ref]}]}).requests,[]);
}
const empty=run({...doc,cards:[]});
assert.ok(empty.ui.viewer.hidden&&empty.ui.map.hidden&&empty.ui.mapLegend.hidden);
const {ui:u,image,load,key,document:dom,requests}=run({...doc,cards:[c,{...c,id:"P03",ref:null,displacement:null,peak_mm:0}]});
assert.equal(u.scope.textContent,doc.header);assert.equal(u.sourceLabel.textContent,doc.reference);
assert.equal(u.scopeNote.textContent,doc.footer);
const vote=u.spirit.children[0],shape=u.shape.children[2],a=image("left").src;
assert.ok(u.inspect.hidden);
assert.ok(vote.disabled);assert.equal(image("reference").style.transform,"scaleX(-1)");
u.map.click();assert.ok(u.map.hidden&&u.map.disabled&&u.mapLegend.hidden);
assert.ok(!requests.includes(c.displacement));
const stale=image("reference");key("ArrowRight");stale.onload();load();assert.ok(vote.disabled);
key("ArrowLeft");assert.equal(image("left").src,a);load();assert.ok(!vote.disabled);
key("1");key("7");assert.equal(vote.attrs["aria-pressed"],"true");assert.equal(shape.attrs["aria-pressed"],"true");
u.eyes.click();assert.equal(image("left").style.width,image("right").style.width);
assert.notEqual(image("right").style.width,"100%");
u.reveal.click();assert.ok(u.map.disabled);load();assert.ok(vote.disabled);assert.equal(image("left").src,c.snapshot[0]);
assert.equal(image("right").src,c.snapshot[1]);assert.equal(u.credit.textContent,doc.credit);
const ticket=JSON.parse(u.summary.value);
assert.equal(ticket.context,doc.context);assert.equal(ticket.votes.length,2);
assert.equal(ticket.votes[0].selected,a===c.snapshot[0]?"original":"linked");
assert.equal(ticket.votes[1].choice,"same");assert.equal(ticket.votes[1].selected,null);
assert.doesNotMatch(u.summary.value,/proof|png|file:|署名/);
assert.ok(!u.inspect.hidden);assert.match(u.alerts.textContent,/依据不足/);
assert.doesNotMatch(u.summary.value,/gap|readout|width|warnings/);
assert.match(u.notes.textContent,/估计内唇开口.*未纳入独立评分/);
assert.ok(!u.map.hidden&&!u.map.disabled&&!requests.includes(c.displacement));
const raw=u.summary.value;
u.map.click();assert.equal(image("mapLayer").src,c.displacement);
assert.ok(u.mapLegend.hidden&&!u.right.hidden);
assert.deepEqual(image("mapLayer").style.width,image("right").style.width);
assert.deepEqual(image("mapLayer").style.top,image("right").style.top);
image("mapLayer").onload();assert.ok(!u.mapLayer.hidden&&!u.mapLegend.hidden&&u.right.hidden);
assert.match(u.mapPeak.textContent,/模型毫米/);assert.match(u.labelB.textContent,/全部调整.*位移图/);
key("f");assert.equal(u.overlay.hidden,false);dom.onkeyup({key:"f"});assert.match(u.labelB.textContent,/位移图/);
u.map.click();assert.ok(u.mapLayer.hidden&&u.mapLegend.hidden&&!u.right.hidden);
assert.equal(image("right").src,c.snapshot[1]);
u.map.click();const interrupted=image("mapLayer");u.map.click();interrupted.onload();
assert.ok(u.mapLayer.hidden&&!u.right.hidden);
u.map.click();image("mapLayer").onerror();assert.match(u.hint.textContent,/读取失败/);
assert.ok(u.mapLayer.hidden&&!u.right.hidden&&!u.map.disabled);
u.map.click();image("mapLayer").onload();u.fold.click();assert.ok(u.mapLayer.hidden&&!u.right.hidden);
u.map.click();const late=image("mapLayer");key("ArrowRight");late.onload();load();
assert.ok(u.map.hidden&&u.mapLayer.hidden&&u.mapLegend.hidden&&!u.right.hidden);
key("ArrowLeft");load();u.map.click();image("mapLayer").onload();
for(const [i,k] of ["eyes","fold","cheek","mouth"].entries()){
  u.layers.children[i+1].click();load();assert.equal(image("right").src,c.regions[k].image);
  assert.ok(u.mapLayer.hidden&&u.mapLegend.hidden&&!u.right.hidden);
  u.map.click();image("mapLayer").onload();assert.equal(image("mapLayer").src,c.displacement);
  assert.equal(image("mapLayer").style.left,image("right").style.left);
  u.map.click();assert.equal(image("right").src,c.regions[k].image);
  assert.equal(image("overlay").src,c.snapshot[0]);key("f");assert.equal(u.overlay.hidden,false);
  dom.onkeyup({key:"f"});assert.equal(u.overlay.hidden,true);
}
assert.equal(u.summary.value,raw);
image("reference").onerror();
assert.ok(u.inspect.hidden && u.fractions.children.length===0);
assert.equal(u.alerts.textContent,"");
for(const src of ["https://example.org/test.png","../other.png","file://host/map.png","linkage-map-002-1234567890abcdef.png"]){
  const rejected=run({...doc,cards:[{...c,displacement:src}]});
  rejected.ui.reveal.click();rejected.load();rejected.ui.map.click();
  assert.ok(rejected.ui.map.hidden&&!rejected.requests.includes(src));
}
const pr={image:"linkage-001-abcdef1234567890.png",displacement:"linkage-map-001-abcdef1234567890.png",peak_mm:.41,regions:{cheek:.41}};
const calib=run({...doc,manual:false,cards:[{...c,personal:pr}]});
const t=calib.ui;
calib.load();t.personal.click();calib.key("3");
assert.ok(t.personal.hidden&&t.personal.disabled&&!calib.requests.includes(pr.image));
t.reveal.click();calib.load();assert.ok(!t.personal.hidden&&!t.personal.disabled);
const orig=t.summary.value;
t.personal.click();calib.load();
assert.equal(calib.image("left").src,pr.image);assert.equal(calib.image("right").src,c.snapshot[1]);
assert.match(t.labelA.textContent,/仅用本张/);assert.match(t.labelB.textContent,/个人校准/);
assert.ok(t.inspect.hidden);assert.match(t.notes.textContent,/面颊/);assert.match(t.notes.textContent,/0.41/);
t.map.click();assert.equal(calib.image("mapLayer").src,pr.displacement);
calib.image("mapLayer").onload();assert.match(t.mapPeak.textContent,/0.41/);assert.match(t.labelB.textContent,/个人校准.*位移图/);
calib.key("f");assert.equal(calib.image("overlay").src,pr.image);assert.match(t.labelB.textContent,/仅用本张/);
calib.document.onkeyup({key:"f"});assert.match(t.labelB.textContent,/位移图/);
t.personal.click();calib.load();assert.equal(calib.image("left").src,c.snapshot[0]);assert.ok(!t.inspect.hidden);
t.personal.click();calib.image("left").onerror();assert.ok(!t.personal.disabled);t.personal.click();calib.load();
assert.equal(calib.image("left").src,c.snapshot[0]);
t.personal.click();calib.load();t.layers.children[2].click();calib.load();
assert.equal(calib.image("right").src,c.regions.fold.image);assert.equal(t.personal.attrs["aria-pressed"],"false");
assert.equal(t.summary.value,orig);assert.doesNotMatch(orig,/personal|peak_mm/);
for(const changes of [{manual:true},{prior:false},{peak_mm:0},{image:"../bad.png"},{image:"linkage-002-abcdef1234567890.png"},{image:"https://example.org/a.png"}]){
  const bad=run({...doc,manual:changes.manual||false,cards:[{...c,prior:changes.prior??true,personal:{...pr,...changes}}]});
  bad.ui.reveal.click();bad.load();bad.ui.personal.click();
  assert.ok(bad.ui.personal.hidden&&bad.ui.personal.disabled&&!bad.requests.includes(changes.image||pr.image));
}
const zero=run({cards:[{...c,snapshot:[c.snapshot[0],c.snapshot[0]]}]});
zero.load();assert.ok(zero.ui.spirit.children[0].disabled);
const regions=Object.fromEntries(Object.entries(c.regions).map(([k,r])=>[k,{...r,applied:k==="mouth"}]));
const partial=run({...doc,cards:[{...c,regions,prior:false,joints:[]}]});
partial.ui.reveal.click();partial.load();
assert.equal(partial.ui.labelB.textContent,"口周修正");
assert.match(partial.ui.notes.textContent,/未启用相邻动作联动/);
assert.match(partial.ui.notes.textContent,/未使用跨组/);
"""
