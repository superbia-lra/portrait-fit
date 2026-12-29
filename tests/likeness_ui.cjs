// Run with node tests/likeness_ui.cjs. No photo files or browser required.
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const assert = require("node:assert/strict");
const html = fs.readFileSync(path.join(__dirname, "../portrait-fit/assets/likeness.html"), "utf8");
assert.equal(html.split("__LIKENESS_DATA__").length, 2);
assert.match(html, /connect-src 'none'/);
assert.doesNotMatch(html, /\.innerHTML|localStorage|sessionStorage|fetch\(/);
const script = new vm.Script(html.split("<script>")[1].split("</script>")[0], {filename:"likeness.html"});
class Element {
  constructor(tag) {
    this.tagName=tag.toUpperCase(); this.style={setProperty(k,v){this[k]=v}}; this.attrs={}; this.children=[];
    this.hidden=false; this.disabled=false; this.value=""; this.textContent="";
  }
  setAttribute(k,v){this.attrs[k]=String(v)}
  append(...els){this.children.push(...els)}
  replaceChildren(...els){this.children=els}
  focus(){this.ownerDocument.activeElement=this}
  click(){if(!this.disabled)this.onclick?.()}
  remove(){}
}
const payload={
  title:"secret v002 98% <img>",notes:["隐藏这条分数 88% <iframe>"],
  cards:[1,2,3].map(n=>({
    id:"P0"+n, photo:[-10,-20,140,180], mirror:n===1,
    ref:["../secret.jpg","file:///E:/a.jpg",null][n-1],
    before:"old"+n+".png",after:"new"+n+".png",brow:n===1?"b.png":null,
    gaze:n===1?"g.png":null,pose:n===1?"p.png":null,tone:n===1?"t.png":null,full:n===1?"bg.png":null,
    focus:{eyes:[.25,.25,.5,.25],nose:[.375,.375,.25,.25],mouth:[.25,.5,.5,.25]}
  }))
};
function run(rand=0,data=payload,href="file:///E:/local/likeness.html"){
  const ui={},downloads=[],files=[],requests=[];
  for(const [,tag,id] of html.matchAll(/<([a-z0-9]+)\b[^>]*?\sid="([a-zA-Z0-9]+)"/gi)){
    assert.ok(!ui[id],"Duplicate id "+id);
    ui[id]=new Element(tag);
  }
  ui.dataset.textContent=JSON.stringify(data);
  const document={
    body:new Element("body"),
    getElementById:id=>{assert.ok(ui[id],"Missing "+id);return ui[id]},
    createElement:tag=>{
      const el=new Element(tag);
      el.ownerDocument=document;
      if(tag==="img")Object.defineProperty(el,"src",{
        set(src){requests.push(src);this.source=src},get(){return this.source}
      });
      if(tag==="a")el.onclick=()=>downloads.push(el);
      return el;
    }
  };
  for(const el of Object.values(ui))el.ownerDocument=document;
  const urls=new Map(),window={location:new URL(href)};
  class MockURL extends URL {
    static createObjectURL(blob){files.push(blob);urls.set("blob:test",blob);return "blob:test"}
    static revokeObjectURL(k){urls.delete(k)}
  }
  const MathMock=Object.assign(Object.create(Math),{random:()=>rand});
  script.runInNewContext({document,window,Math:MathMock,URL:MockURL,Blob,setTimeout:fn=>fn()});
  const img=id=>ui[id].children[0];
  const loaded=()=>["reference","left","right"].forEach(id=>img(id)?.onload?.());
  function key(key,target=document.body,extra={}){
    let used=false;
    document.onkeydown({key,target,preventDefault(){used=true},...extra});
    return used;
  }
  return {ui,img,loaded,key,downloads,files,urls,document,window,requests};
}
const checks=[];
for(const href of ["https://example.org/local/likeness.html","http://localhost/likeness.html",
  "file://server/people/likeness.html","file:////server/people/likeness.html","about:blank"]){
  const net=run(0,payload,href);
  assert.deepEqual(net.requests,[],"No image requests from "+href);
  assert.equal(net.ui.viewer.hidden,true);
  assert.match(net.ui.intro.textContent,/本机/);
  assert.equal(net.key("ArrowRight"),false);
  net.ui.reveal.click();assert.deepEqual(net.requests,[]);
}
assert.match(html,/img-src file:;/);
assert.match(html,/<span id="count"[^>]*aria-live="polite"[^>]*aria-atomic="true"/);
for(const ref of ["file://server/photo.jpg","file:////server/share.jpg","file:///%5C%5Chost/photo.jpg",
  "file://///server/img.jpg","%2f%2Fserver/share.jpg","\\\\server\\photo.png","//server/photo.jpg","data:image/png,private"]){
  const blocked=run(0,{...payload,cards:[{...payload.cards[0],ref}]});
  assert.ok(!blocked.requests.includes(ref),"Blocked non-local reference "+ref);
}
const localName="../%E4%BA%BA%20%231.jpg";
assert.ok(run(0,{...payload,cards:[{...payload.cards[0],ref:localName}]}).requests.includes(localName));
for(const rand of [0,.99]){
  const {ui:u,img,loaded,key,downloads,files,urls,document,window}=run(rand);
  assert.equal(u.tabs.children.length,3);
  assert.equal(u.pickA.disabled,true);
  assert.equal(u.details.hidden,true);
  assert.equal(u.heading.textContent.includes("secret"),false);
  assert.equal(u.title.textContent,"");assert.equal(u.notes.textContent,"");
  assert.equal(u.summary.value,"");
  assert.deepEqual([u.labelA.textContent,u.labelB.textContent],["A","B"]);
  assert.equal(img("reference").style.left,"-10%");
  assert.equal(img("reference").style.transform,"scaleX(-1)");
  const a=img("left").src;
  assert.deepEqual([a,img("right").src].sort(),["new1.png","old1.png"]);
  loaded();
  assert.equal(key("1"),true);
  assert.equal(u.pickA.attrs["aria-pressed"],"true");
  key("1");assert.equal(u.pickA.attrs["aria-pressed"],"false");
  key("1");
  assert.equal(key("ArrowRight",u.reviewer),false);
  assert.equal(key("ArrowRight",undefined,{altKey:true}),false);
  u.tabs.children[0].focus();
  assert.equal(key("ArrowRight",document.activeElement),true);
  assert.equal(document.activeElement,u.tabs.children[1]);
  assert.match(u.count.textContent,/P02/);
  assert.equal(img("reference").src,"file:///E:/a.jpg");
  assert.equal(img("reference").style.transform,"none");
  assert.equal(img("left").src,a.replace("1","2"));
  assert.equal(u.pickB.disabled,true);
  loaded();
  u.neither.click();
  u.tabs.children[0].click();loaded();
  assert.equal(u.pickA.attrs["aria-pressed"],"true");
  u.reveal.click();
  assert.equal(u.details.hidden,false);
  assert.equal(u.blind.hidden,true);
  assert.equal(u.pickA.disabled,true);
  assert.equal(key("2"),false);
  assert.equal(u.title.textContent,payload.title);
  assert.equal(u.notes.textContent,payload.notes[0]);
  assert.equal(img("left").src,"old1.png");
  assert.equal(img("right").src,"new1.png");
  u.eyes.click();
  assert.equal(u.sheet.style["--ratio"],"0.5 / 0.25");
  assert.equal(img("left").style.left,"-50%");
  assert.equal(img("left").style.width,"200%");
  assert.equal(img("reference").style.left,"-70%");
  assert.equal(img("reference").style.height,"720%");
  assert.equal(img("reference").style.transform,"scaleX(-1)");
  loaded();img("overlay").onload();
  assert.equal(img("overlay").src,img("left").src);
  assert.equal(img("overlay").style.width,"200%");
  assert.equal(key("f"),true);assert.equal(u.overlay.hidden,false);
  document.onkeyup({key:"f"});assert.equal(u.overlay.hidden,true);
  u.flash.onpointerdown({button:0,pointerId:1});assert.equal(u.overlay.hidden,false);
  window.onblur();assert.equal(u.overlay.hidden,true);
  u.nose.click();assert.equal(img("left").style.width,"400%");
  u.mouth.click();assert.equal(img("right").style.top,"-200%");
  for(const [mode,src] of [["brow","b.png"],["gaze","g.png"],["pose","p.png"],["tone","t.png"],["full","bg.png"]]){
    u[mode].click();
    assert.equal(img("left").src,"new1.png");
    assert.equal(img("right").src,src);
  }
  u.face.click();assert.equal(img("right").style.width,"100%");
  key("ArrowRight",u.full);
  assert.equal(document.activeElement,u.tabs.children[1]);
  assert.match(u.count.textContent,/P02/);
  assert.equal(u.brow.disabled,true);
  assert.equal(img("right").src,"new2.png");
  assert.equal(img("left").src,"old2.png");
  const report=JSON.parse(u.summary.value);
  assert.equal(report.reviewer,"unspecified");
  assert.deepEqual(report.votes,[
    {id:"P01",choice:"A",selected:a==="old1.png"?"before":"after"},
    {id:"P02",choice:"neither",selected:null}
  ]);
  u.reviewer.value="familiar";u.reviewer.onchange();
  assert.equal(JSON.parse(u.summary.value).reviewer,"familiar");
  assert.doesNotMatch(u.summary.value,/secret|file:|\.jpg|\.png|iframe|\/|\\|98%/);
  u.save.click();assert.equal(downloads.length,1);
  assert.equal(downloads[0].href,"blob:test");
  assert.match(downloads[0].download,/\.json$/);
  assert.equal(urls.size,0);
  assert.match(files[0].type,/application\/json/);
  const shown=u.summary.value;
  checks.push(files[0].text().then(t=>assert.equal(t,shown)));
}
assert.notEqual(run(0).img("left").src,run(.99).img("left").src);
const x=run(),old=x.img("reference");
x.ui.tabs.children[1].click();x.img("left").onload();x.img("right").onload();
old.onload();assert.equal(x.ui.pickB.disabled,true);
x.img("reference").onerror();assert.equal(x.ui.pickA.disabled,true);
x.ui.tabs.children[2].click();x.loaded();
assert.equal(x.ui.pickA.disabled,true);
x.ui.reveal.click();assert.equal(x.ui.details.hidden,false);
assert.deepEqual(JSON.parse(x.ui.summary.value).votes,[]);
assert.equal(x.ui.save.disabled,true);
const bad=run(0,{...payload,cards:[{...payload.cards[0],ref:"https://example.org/secret.jpg",before:"//remote/share.png",id:"private/path",focus:{eyes:[0,0,0,.5]}}]});
bad.loaded();assert.ok(!bad.img("reference")?.src && !bad.img("left")?.src);
bad.ui.reveal.click();assert.equal(bad.ui.eyes.disabled,true);
assert.equal(run(0,{...payload,cards:[]}).ui.viewer.hidden,true);
const same=run();same.loaded();same.ui.same.click();same.ui.reveal.click();
assert.equal(JSON.parse(same.ui.summary.value).votes[0].choice,"same");
const anon=run(0,{...payload,cards:[{...payload.cards[0],id:"private/path"}]});
anon.loaded();anon.ui.pickB.click();anon.ui.reveal.click();
anon.ui.reviewer.value="file:///C:/private";anon.ui.reviewer.onchange();
assert.equal(JSON.parse(anon.ui.summary.value).reviewer,"unspecified");
assert.deepEqual(JSON.parse(anon.ui.summary.value).votes,[{id:"P01",choice:"B",selected:"after"}]);
assert.doesNotMatch(anon.ui.summary.value,/private/);
// Optional end-to-end check with an already generated local report. Only the
// trusted repository template is executed. Page contents enter the mock as data.
if(process.argv.length>2){
  const {pathToFileURL,fileURLToPath}=require("node:url");
  for(const file of process.argv.slice(2)){
    const address=pathToFileURL(path.resolve(file));
    const raw=fs.readFileSync(file,"utf8");
    const match=raw.match(/id="dataset">([\s\S]*?)<\/script>/);
    assert.ok(match);
    const data=JSON.parse(match[1]);
    const lf=s=>s.replace(/\r\n/g,"\n");
    assert.ok(lf(raw)===lf(html.replace("__LIKENESS_DATA__",()=>match[1])),"Report template mismatch");
    assert.ok(data.cards.length>0);
    for(const rand of [0,.95]){
      const t=run(rand,data,address.href);
      for(let i=0;i<data.cards.length;i++){
        t.ui.tabs.children[i].click();t.loaded();
        t.ui.same.click();
      }
      t.ui.reveal.click();
      assert.equal(JSON.parse(t.ui.summary.value).votes.length,data.cards.length);
      for(let i=0;i<data.cards.length;i++){
        const c=data.cards[i];
        t.ui.tabs.children[i].click();t.loaded();
        for(const kind of ["geometry","brow","gaze","pose","tone","full"]){
          const u=t.ui[kind];
          assert.equal(u.disabled,kind!=="geometry"&&!c[kind]);
          if(u.disabled) continue;
          u.click();t.loaded();
          assert.equal(t.img("right").src,kind==="geometry"?c.after:c[kind]);
          for(const area of ["nose","eyes","mouth","face"]){
            t.ui[area].click();
            assert.ok(Number.parseFloat(t.img("right").style.width)>=100-1e-7);
          }
        }
      }
      for(const ref of new Set(t.requests)){
        const u=new URL(ref,address);
        assert.equal(u.protocol,"file:");assert.equal(u.host,"");
        assert.ok(fs.statSync(fileURLToPath(u)).size);
      }
    }
    console.log("Simulated controls and real local targets checked for",data.cards.length,"views.");
  }
}
Promise.all(checks).then(()=>console.log("Likeness page checks passed (synthetic DOM, no photos)."))
  .catch(err=>{console.error(err);process.exitCode=1});
