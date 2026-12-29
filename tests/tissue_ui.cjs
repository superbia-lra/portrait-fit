// node tests/tissue_ui.cjs [path/to/review/tissue.html ...]
// Execute only the checked-in template. Optional reports supply data, not code.
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const assert=require("node:assert/strict");
const {pathToFileURL,fileURLToPath}=require("node:url");
const html=fs.readFileSync(path.join(__dirname,"../portrait-fit/assets/tissue.html"),"utf8");
assert.equal(html.split("__TISSUE_DATA__").length,2);
assert.match(html,/connect-src 'none'/);
assert.match(html,/img-src file:;/);
assert.doesNotMatch(html,/\.innerHTML|localStorage|sessionStorage|fetch\(|XMLHttpRequest/);
const script=new vm.Script(html.split("<script>")[1].split("</script>")[0],{filename:"tissue.html"});
class Element{
  constructor(tag){
    this.tagName=tag.toUpperCase();this.children=[];this.attrs={};this.style={};
    this.disabled=false;this.hidden=false;this.value="";this.textContent="";
  }
  append(...children){this.children.push(...children)}
  replaceChildren(...children){this.children=children}
  setAttribute(k,v){this.attrs[k]=String(v)}
  focus(){this.ownerDocument.activeElement=this}
  click(){if(!this.disabled)this.onclick?.()}
  remove(){}
}
const fixture={
  title:"PRIVATE PROJECT v123",credit:"PRIVATE CREDIT",notes:["PRIVATE NOTES"],applied:true,
  cards:[1,2,3].map(i=>({
    id:"P0"+i,ref:["../PRIVATE%20IMAGE.jpg","file:///E:/test.jpg",null][i-1],
    mirror:i===1,photo:[-5,-6,126,173],motion:i===1,
    focus:{upper:[.25,.125,.5,.5],middle:[.375,.5,.25,.25],lower:[.25,.5,.5,.5]},
    signals:i===1?["mouth","cheeks","lower_lids","transition"]:[],
    neutral:["na"+i+".png","nb"+i+".png"],snapshot:["sa"+i+".png","sb"+i+".png"],
    fixed:i===1?"fixed.png":"sb"+i+".png"
  }))
};
function run(data=fixture,rand=.99,href="file:///E:/review/tissue.html"){
  const ui={},requests=[],files=[],downloads=[],urls=new Set();
  for(const [,tag,id] of html.matchAll(/<([a-z0-9]+)\b[^>]*?\sid="([a-zA-Z0-9]+)"/gi)){
    assert.ok(!ui[id],"Duplicate id "+id);ui[id]=new Element(tag);
  }
  ui.dataset.textContent=JSON.stringify(data);
  const document={
    body:new Element("body"),getElementById(id){assert.ok(ui[id],"Unknown "+id);return ui[id]},
    createElement(tag){
      const el=new Element(tag);
      el.ownerDocument=document;
      if(tag==="img")Object.defineProperty(el,"src",{
        get(){return this.source},set(src){requests.push(src);this.source=src}
      });
      if(tag==="a")el.onclick=()=>downloads.push(el);
      return el;
    }
  };
  for(const el of Object.values(ui))el.ownerDocument=document;
  class MockURL extends URL{
    static createObjectURL(blob){files.push(blob);urls.add("blob:local");return "blob:local"}
    static revokeObjectURL(url){urls.delete(url)}
  }
  const window={location:new URL(href)};
  const MathMock=Object.assign(Object.create(Math),{random:()=>rand});
  script.runInNewContext({document,window,Math:MathMock,URL:MockURL,Blob,setTimeout:fn=>fn()});
  const img=k=>ui[k].children[0];
  const loaded=()=>["reference","left","right","overlay"].forEach(k=>img(k)?.onload?.());
  function key(key,target=document.body,more={}){
    let used=false;
    document.onkeydown({key,target,preventDefault(){used=true},...more});
    return used;
  }
  return {ui,img,loaded,key,document,requests,files,downloads,urls};
}
const one=overrides=>({...fixture,cards:[{...fixture.cards[0],...overrides}]});
for(const href of ["https://example.org/review","http://localhost/tissue.html","file://other/share/page.html",
                   "file:////server/share/page.html","about:blank"]){
  const x=run(fixture,0,href);
  x.ui.reveal.click();x.ui.neutral.click();
  assert.equal(x.ui.viewer.hidden,true);assert.deepEqual(x.requests,[]);
  assert.match(x.ui.intro.textContent,/本机/);assert.equal(x.key("ArrowRight"),false);
}
for(const ref of ["//server/share","file://other/a","file:////other/a","file:///%5c%5Cother/a","%2f%2Fother/a",
                  "\\\\other\\share","https://example.org/a","data:image/png,test","javascript:test()"]){
  const x=run(one({ref,snapshot:[ref,ref]}));
  assert.deepEqual(x.requests,[]);assert.equal(x.ui.pickA.disabled,true);
}
assert.ok(run(one({ref:"../%E4%BA%BA%20%231.jpg"})).requests.includes("../%E4%BA%BA%20%231.jpg"));
assert.equal(run({...fixture,cards:[]}).ui.viewer.hidden,true);
assert.notEqual(run(one({}),.01).img("left").src,run(one({}),.99).img("left").src);
const checks=[];
for(const rand of [.01,.99]){
  const {ui:u,img,loaded,key,document,files,downloads,urls}=run(fixture,rand);
  assert.equal(u.tabs.children.length,3);
  assert.equal(u.details.hidden,true);assert.equal(u.motion.hidden,true);assert.equal(u.fixed.hidden,true);
  assert.equal(u.actions.textContent,"");assert.equal(u.face.attrs["aria-pressed"],"true");
  for(const id of ["title","credit","notes","verdict"])assert.equal(u[id].textContent,"");
  assert.equal(u.summary.value,"");assert.equal(u.pickA.disabled,true);
  assert.equal(img("reference").style.transform,"scaleX(-1)");
  assert.equal(img("reference").style.left,"-5%");assert.equal(img("reference").style.height,"173%");
  const a=img("left").src;
  u.upper.click();
  assert.equal(img("left").src,a);
  assert.equal(img("left").style.left,"-50%");assert.equal(img("right").style.top,"-25%");
  assert.equal(img("reference").style.left,"-60%");assert.equal(img("reference").style.width,"252%");
  assert.equal(img("reference").style.transform,"scaleX(-1)");
  assert.deepEqual([a,img("right").src].sort(),fixture.cards[0].snapshot);
  assert.deepEqual([u.labelA.textContent,u.labelB.textContent],["A","B"]);
  assert.equal(img("left").alt,"A");
  loaded();assert.ok(key("1"));assert.equal(u.pickA.attrs["aria-pressed"],"true");
  key("1");assert.equal(u.pickA.attrs["aria-pressed"],"false");key("1");
  u.neutral.click();
  assert.equal(img("left").style.width,"200%");assert.equal(u.actions.textContent,"");
  assert.equal(img("left").src,a.replace("s","n"));
  assert.equal(u.pickB.disabled,true);loaded();u.pickB.click();
  u.snapshot.click();loaded();assert.equal(u.pickA.attrs["aria-pressed"],"true");
  assert.equal(key("ArrowRight",u.summary),false);
  assert.equal(key("ArrowRight",undefined,{ctrlKey:true}),false);
  assert.equal(key("ArrowRight"),true);assert.equal(document.activeElement,u.tabs.children[1]);
  assert.equal(img("reference").style.transform,"none");assert.equal(img("reference").src,"file:///E:/test.jpg");
  loaded();u.neither.click();u.neutral.click();loaded();u.same.click();
  u.tabs.children[0].click();u.snapshot.click();loaded();assert.equal(img("left").src,a);
  u.reveal.click();
  assert.equal(u.details.hidden,false);assert.equal(u.blind.hidden,true);assert.equal(u.pickA.disabled,true);
  assert.equal(key("3"),false);assert.equal(u.title.textContent,fixture.title);
  assert.equal(u.credit.textContent,fixture.credit);assert.equal(u.notes.textContent,fixture.notes[0]);
  assert.match(u.actions.textContent,/嘴角横向变化、面颊抬升、下睑联动/);
  assert.match(u.actions.textContent,/鼻唇过渡.*推测.*真实组织厚度/);
  assert.equal(img("left").src,"sa1.png");assert.equal(img("right").src,"sb1.png");
  assert.deepEqual([u.labelA.textContent,u.labelB.textContent],["0.2","0.3"]);
  assert.equal(u.flash.disabled,true);loaded();assert.equal(u.flash.disabled,false);
  assert.equal(img("overlay").src,img("left").src);
  assert.equal(img("overlay").style.left,"-50%");
  u.middle.click();assert.equal(img("overlay").style.top,"-200%");
  assert.equal(img("reference").style.top,"-224%");assert.equal(img("right").style.width,"400%");
  assert.equal(key("f"),true);assert.equal(u.overlay.hidden,false);
  document.onkeyup({key:"f"});assert.equal(u.overlay.hidden,true);assert.equal(u.labelB.textContent,"0.3");
  u.flash.onpointerdown({button:0,pointerId:1});assert.equal(u.overlay.hidden,false);
  const previous=img("overlay");
  u.fixed.click();assert.equal(img("left").src,"sa1.png");assert.equal(img("right").src,"fixed.png");
  assert.equal(u.overlay.hidden,true);previous.onload();assert.equal(u.flash.disabled,true);
  u.motion.click();assert.equal(img("left").src,"fixed.png");assert.equal(img("right").src,"sb1.png");
  assert.equal(img("overlay").style.width,"400%");u.lower.click();
  assert.equal(img("overlay").style.top,"-100%");u.face.click();
  assert.equal(img("overlay").style.width,"100%");assert.equal(img("reference").style.width,"126%");
  loaded();assert.equal(img("overlay").src,"fixed.png");
  u.flash.onpointerdown({button:0,pointerId:1});u.flash.onpointercancel();
  assert.equal(u.overlay.hidden,true);assert.match(u.labelB.textContent,/开启/);
  key("ArrowRight");assert.equal(u.motion.disabled,true);assert.equal(u.fixed.disabled,true);
  assert.equal(u.actions.textContent,"");
  assert.equal(img("right").src,"sb2.png");
  u.neutral.click();assert.equal(img("left").src,"na2.png");assert.equal(img("right").src,"nb2.png");
  const raw=u.summary.value,report=JSON.parse(raw);
  assert.equal(report.context,"tissue_fit_photo_review");
  assert.doesNotMatch(raw,/PRIVATE|file:|\.jpg|\.png|\/|\\|title|credit|reviewer/);
  const A=a==="sa1.png"?"0.2":"0.3",B=A==="0.2"?"0.3":"0.2";
  assert.deepEqual(report.votes.slice(0,2),[
    {id:"P01",mode:"snapshot",A,B,choice:"A",selected:A},
    {id:"P01",mode:"neutral",A,B,choice:"B",selected:B},
  ]);
  assert.deepEqual(report.votes.slice(2).map(v=>[v.choice,v.selected]),[["neither",null],["same",null]]);
  u.pickA.click();assert.equal(u.summary.value,raw);u.save.click();
  assert.equal(downloads.length,1);assert.equal(downloads[0].href,"blob:local");
  assert.match(downloads[0].download,/\.json$/);assert.equal(urls.size,0);
  checks.push(files[0].text().then(t=>assert.equal(t,raw)));
}
const late=run(),stale=late.img("reference");
const invalid=run(one({focus:{upper:[0,0,0,.3],middle:[.9,.5,.3,.3]}}));
assert.equal(invalid.ui.upper.disabled,true);assert.equal(invalid.ui.middle.disabled,true);
assert.equal(invalid.ui.lower.disabled,true);assert.equal(invalid.ui.face.disabled,false);
late.ui.tabs.children[1].click();late.img("left").onload();late.img("right").onload();
stale.onload();assert.equal(late.ui.pickB.disabled,true);
late.img("reference").onerror();assert.equal(late.ui.pickB.disabled,true);
late.ui.tabs.children[2].click();late.loaded();assert.equal(late.ui.pickB.disabled,true);
late.ui.reveal.click();assert.deepEqual(JSON.parse(late.ui.summary.value).votes,[]);
assert.equal(late.ui.save.disabled,true);
const anonymous=run(one({id:"../PRIVATE.jpg"}));
anonymous.loaded();anonymous.ui.pickA.click();anonymous.ui.reveal.click();
assert.equal(JSON.parse(anonymous.ui.summary.value).votes[0].id,"P01");
const inactive=run({...fixture,applied:false});
inactive.loaded();assert.equal(inactive.ui.pickA.disabled,false);
inactive.ui.neutral.click();inactive.loaded();assert.equal(inactive.ui.pickA.disabled,true);
inactive.ui.snapshot.click();inactive.ui.tabs.children[1].click();inactive.loaded();
assert.equal(inactive.ui.pickA.disabled,true);assert.match(inactive.ui.hint.textContent,/没有启用/);
inactive.ui.reveal.click();inactive.ui.tabs.children[0].click();inactive.ui.motion.click();inactive.loaded();
assert.doesNotMatch(inactive.ui.hint.textContent,/没有启用/);
for(const file of process.argv.slice(2)){
  const address=pathToFileURL(path.resolve(file)),raw=fs.readFileSync(file,"utf8");
  const match=raw.match(/id="dataset">([\s\S]*?)<\/script>/);
  assert.ok(match);
  const lf=s=>s.replace(/\r\n/g,"\n");
  assert.ok(lf(raw)===lf(html.replace("__TISSUE_DATA__",()=>match[1])),"Report template mismatch");
  const data=JSON.parse(match[1]);
  for(const rand of [.01,.99]){
    const x=run(data,rand,address.href);
    if(!data.cards.length){assert.equal(x.ui.viewer.hidden,true);continue}
    let expected=0;
    for(const [i,c] of data.cards.entries()){
      x.ui.tabs.children[i].click();
      for(const mode of ["snapshot","neutral"]){
        x.ui[mode].click();x.loaded();
        const can=Boolean(c.ref&&(data.applied||mode==="snapshot"&&c.motion));
        assert.equal(!x.ui.same.disabled,can);
        if(can){x.ui.same.click();expected++}
      }
    }
    x.ui.reveal.click();assert.equal(JSON.parse(x.ui.summary.value).votes.length,expected);
    for(const [i,c] of data.cards.entries()){
      x.ui.tabs.children[i].click();
      for(const [m,pair] of [["neutral",c.neutral],["snapshot",c.snapshot],
                             ["fixed",[c.snapshot[0],c.fixed]],["motion",[c.fixed,c.snapshot[1]]]]){
        if(x.ui[m].disabled)continue;
        x.ui[m].click();x.loaded();assert.deepEqual([x.img("left").src,x.img("right").src],pair);
        for(const area of ["upper","middle","lower","face"]){
          x.ui[area].click();
          for(const k of ["right","overlay"]){
            assert.equal(x.img(k).style.width,x.img("left").style.width);
            assert.equal(x.img(k).style.top,x.img("left").style.top);
          }
        }
      }
    }
    for(const source of new Set(x.requests)){
      const url=new URL(source,address);
      assert.equal(url.protocol,"file:");assert.equal(url.host,"");
      assert.ok(fs.statSync(fileURLToPath(url)).size);
    }
  }
  console.log("Verified generated report and local targets for",data.cards.length,"views.");
}
Promise.all(checks).then(()=>console.log("Static tissue review UI passed (synthetic DOM)."))
  .catch(e=>{console.error(e);process.exitCode=1});
