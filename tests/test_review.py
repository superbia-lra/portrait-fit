from pathlib import Path
import numpy as np
import json
import pytest
from PIL import Image

from portrait_fit.camera import project, intrinsics
from portrait_fit.head import load_head
from portrait_fit.store import digest

H = load_head()


def demo(tmp_path):
    p = tmp_path/"proof 01.png"
    Image.new("RGB",(580,800), "#fafafa").save(p)
    K=intrinsics(580,800,1260.)
    view = {"index":0,"K":K.tolist(),"R":np.diag([1.,-1.,-1.]).tolist(),"t":[0.,0.,62.],
            "expression":[0.]*len(H.dE),"used_ids":[33,133,263,362,168]}
    xy, w = np.zeros((478,2)), np.zeros(478)
    xy[H.ids] = project(H.L, K, view["R"], view["t"])
    w[H.ids] = 1.
    row = dict(width=580,height=800,path=str(p),sha256=digest(p),group="day A",status="ok",
               xy=xy.tolist(),weights=w.tolist(),source="detector",transform={"mirror":False})
    return view, row


def test_review_offline_view_and_reference_digest(tmp_path):
    from portrait_fit.review import write_review
    v,r = demo(tmp_path)
    out = tmp_path/"review"
    b=np.zeros(len(H.dV))
    metrics=write_review(out, "v001 <script>alert(1)</script>", [r], b, [v], b, [v], head=H)
    html=(out/"index.html").read_text(encoding="utf8")
    assert "<script>alert(1)" not in html and "https://" not in html
    assert "proof%2001.png" in html and str(tmp_path) not in html
    assert (out/"view-001.png").is_file()
    assert "type=\"range\"" in html and "同机位" in html
    assert metrics["views"][0]["mode"] == "development"
    assert metrics["views"][0]["reference_ok"] is True
    assert json.loads((out/"metrics.json").read_text(encoding="utf8")) == metrics
    Path(r["path"]).write_bytes(b"replaced")
    new=tmp_path/"next"
    checked=write_review(new,"v001",[r],b,[v],b,[v],check=True,kinds=["fresh"],head=H)
    assert checked["views"][0]["reference_ok"] is False
    assert "proof%2001.png" not in (new/"index.html").read_text(encoding="utf8")
    assert checked["views"][0]["kind"] == "fresh"


def test_check_rejects_anchor_overlap_and_hides_bad_observations(tmp_path):
    from portrait_fit.review import write_review
    v,r=demo(tmp_path)
    b=np.zeros(len(H.dV))
    with pytest.raises(ValueError):
        write_review(tmp_path/"leak","bad",[r],b,[v],b,[dict(v,used_ids=[1,4,199])],
                     check=True,kinds=["fresh"],head=H)
    checked=write_review(tmp_path/"empty","v001",[dict(r,status="skip",reason="no_face")],
                         b,[],b,[],check=True,kinds=["unverified"],head=H)
    assert checked["skipped"] and not checked["views"]
    assert (tmp_path/"empty"/"index.html").is_file()


def test_no_freshness_for_missing_comparison(tmp_path):
    from portrait_fit.review import write_review
    v,r=demo(tmp_path)
    b=np.zeros(len(H.dV))
    checked=write_review(tmp_path/"none","v001",[r],b,[],b,[v],check=True,kinds=["fresh"],head=H)
    assert checked["skipped"] and not checked["views"]


def test_five_views_do_not_claim_an_unobserved_side():
    from portrait_fit.review import neutral_evidence
    items=[dict(label=str(a),path="neutral/"+n+".png") for a,n in
           [(-90,"right-90"),(-45,"right-45"),(0,"front"),(45,"left-45"),(90,"left-90")]]
    data=neutral_evidence(items,[dict(yaw=3.,id="P01"),dict(yaw=36.,id="P05")])
    assert [r["support"] for r in data]==[[],[],["P01"],["P05"],[]]
    assert all("support" not in n for n in items)

