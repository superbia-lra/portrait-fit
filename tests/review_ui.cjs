// Offline unit test for the template's scripts. No browser or access to user files.
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const page = fs.readFileSync(path.join(__dirname,"../portrait-fit/assets/review.html"),"utf8");
const code = page.split("<script>")[1].split("</script>")[0];
const script = new vm.Script(code, {filename:"review.html"});
class Element {
  constructor(tag) {
    this.tagName=tag.toUpperCase(); this.children=[]; this.attrs={}; this.style={};
  }
  set textContent(t) {this.text=t; this.children=[];}
  get textContent() {return this.text;}
  setAttribute(k,v){this.attrs[k]=v;}
  removeAttribute(k){delete this[k];delete this.attrs[k];}
  toggleAttribute(k,on){this[k]=on;}
  append(...elems){this.children.push(...elems);}
  replaceChildren(){this.children=[];}
}
const errors={median_px:3.,median_over_h:.02,p90_px:7.,p90_over_h:.048};
const all={base:errors,candidate:errors,common:7,planned:9,lost:[1],gained:[]};
const row={id:"P01",yaw:15,name:"眼镜 <img>.jpg",kind:"development",source:"detector",scale_px:151,
  regions:{nose:all},all,macro:all};
const c1={ref:"../source.jpg",photo:[-2,12,130,171],mirror:true,mesh:"image.png",base:"start.png",markers:[[1,2,3,4]]};
const c2={...c1,ref:null,mirror:false,mesh:"view2.png",base:"old2.png",markers:[]};
const payload={summary:{views:[row,{...row,id:"P02",kind:"recheck",source:"manual_sparse",scale_px:null}],count:3,
 title:"v001",base_label:"初始",coverage:{nose:{depth_supported:false}},neutral:[{label:"正面",path:"front.png"}],
 skipped:[{id:"P03",name:"bad.jpg",reason:"no_face"}],credit:"示例",brow_sources:2},cards:[c1,c2]};
function run(mock) {
  const ui={};
  for(const [,tag,id] of page.matchAll(/<([a-z0-9]+)\b[^>]*?\sid="([a-zA-Z0-9]+)"/gi)) {
    assert.ok(!(id in ui),"Duplicate id "+id);
    ui[id]=new Element(tag);
  }
  ui.dataset.textContent=JSON.stringify(mock);ui.alpha.value="48";
  const document={getElementById:id=>{assert.ok(ui[id],"Missing id "+id);return ui[id];},
    createElement:tag=>new Element(tag),createTextNode:t=>t};
  vm.createContext(document);
  script.runInNewContext({document});
  return {ui,document};
}
const {ui:u,document:d}=run(payload);
assert.equal(u.reference.src,c1.ref);
assert.equal(u.reference.style.transform,"scaleX(-1)");
assert.equal(u.copy.style.left,"-2%");
assert.equal(u.fitted.style.opacity,.48);
assert.equal(u.tabs.children.length,2);
assert.equal(u.strip.children[0].href,"front.png");
assert.equal(u.filename.textContent,"P01  /  眼镜 <img>.jpg");
assert.equal(u.region.children.length,1);
assert.match(u.macro.textContent,/八项/);
assert.match(u.depth.textContent,/不足/);
assert.match(u.skipped.textContent,/未检出/);
assert.equal(u.guide.src,"features.png");
u.before.onclick();assert.equal(u.mesh.src,"start.png");
assert.equal(u.fitted.src,"image.png");
u.alpha.value="67";u.alpha.oninput();assert.equal(u.fitted.style.opacity,.67);
u.show.checked=true;u.show.onchange();assert.equal(u.marks.hidden,false);
assert.match(u.marks.innerHTML,/circle/);
d.onkeydown({target:u.alpha,key:"ArrowRight"});assert.equal(u.mesh.src,"start.png");
d.onkeydown({target:u.before,key:"ArrowRight"});assert.equal(u.mesh.src,"old2.png");
assert.equal(u.fitted.src,"view2.png");assert.equal(u.reference.hidden,true);
assert.equal(u.marks.innerHTML,"");assert.equal(u.reference.src,undefined);
assert.match(u.src.textContent,/人工/);assert.match(u.explain.textContent,/仅显示/);
u.actual.onclick();assert.equal(u.mesh.src,"view2.png");
u.tabs.children[0].onclick();assert.equal(u.mesh.src,"image.png");
assert.equal(u.reference.hidden,false);
const none=run({summary:{...payload.summary,check:true,views:[],neutral:[],brow_sources:0},cards:[]});
assert.equal(none.ui.viewer.hidden,true);
const chk=run({summary:{...payload.summary,check:true,views:[{...row,kind:"fresh",macro:null}],
  method:"macro8",neutral:[],brow_sources:0},cards:[c1]});
assert.match(chk.ui.kind.textContent,/首次/);
assert.match(chk.ui.macro.textContent,/大形/);
assert.match(chk.ui.explain.textContent,/不参与/);
const recheck=run({summary:{...payload.summary,check:true,views:[{...row,kind:"recheck",macro:null}],
  neutral:[],brow_sources:0},cards:[c1]});
assert.match(recheck.ui.depth.textContent,/回查/);
assert.doesNotMatch(recheck.ui.depth.textContent,/检查照片不参与本版形状求解/);
assert.match(recheck.ui.depth.textContent,/头形/);
console.log("UI script checks passed (synthetic DOM only).");

