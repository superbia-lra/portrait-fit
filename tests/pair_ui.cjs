const vm=require("node:vm"),assert=require("node:assert/strict");
const page=require("node:fs").readFileSync(require("node:path").join(__dirname,"../portrait-fit/assets/pair.html"),"utf8");
const script=new vm.Script(page.split("<script>")[1].split("</script>")[0]);
class E{
  constructor(){this.style={};this.children=[];this.attr={};this.value="";}
  append(el){this.children.push(el)}
  setAttribute(k,v){this.attr[k]=v}
  removeAttribute(k){delete this[k]}
}
function run(order){
 const ui={};
 for (const [,id] of page.matchAll(/\sid="([A-Za-z0-9]+)"/g)) {assert.ok(!ui[id]); ui[id]=new E()}
 const data={versions:["v001","v002"],cards:[1,2].map(i=>({id:"P0"+i,ref:"ref"+i+".jpg",photo:[0,-1,100,100],mirror:i===1,images:["old"+i,"new"+i]}))};
 ui.dataset.textContent=JSON.stringify(data);
 const document={getElementById:id=>{assert.ok(ui[id],id);return ui[id]},createElement:()=>new E()};
 script.runInNewContext({document,Math:Object.assign(Object.create(Math),{random:()=>order})});
 return ui;
}
for (const rand of [0,.99]){
 const u=run(rand);
 assert.equal(u.tabs.children.length,2);
 assert.equal(u.reveal.disabled,true);
 assert.equal(u.summary.hidden,true);
 assert.equal(u.reference.style.transform,"scaleX(-1)");
 u.reference.onload();u.left.onload();u.right.onload();
 const left=u.left.src, right=u.right.src;
 assert.deepEqual([left,right].sort(),["new1","old1"]);
 u.region.value="下颌";u.region.onchange();
 u.pickA.onclick();
 assert.equal(u.reveal.disabled,false);
 u.tabs.children[1].onclick();
 assert.equal(u.left.src,left.replace("1","2"));
 assert.equal(u.reference.style.transform,"none");
 u.reference.onload();u.left.onload();u.right.onload();
 u.neither.onclick();u.reveal.onclick();
 assert.equal(u.summary.hidden,false);
 assert.ok(u.summary.value.includes(left=="new1"?"P01 · 下颌 · A（v002）":"P01 · 下颌 · A（v001）"));
 assert.ok(u.summary.value.includes("都不像"));
 assert.ok(u.neither.disabled && u.pickA.disabled);
}
assert.notEqual(run(0).left.src,run(.99).left.src);
const x=run(0);
x.reference.onerror();
assert.equal(x.pickA.disabled,true);assert.equal(x.reveal.disabled,true);
console.log("Pair page controls passed (synthetic DOM).");
