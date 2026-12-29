"""Verify that only the cross-session response changes in the extra panel."""
from copy import deepcopy

import numpy as np
import pytest

from portrait_fit import link_review as review, linkage, link_solver, link_score, link_map
from test_link_review import case, read, H


def setup_example(tmp_path,monkeypatch):
    args=case(tmp_path)
    result=args["result"]
    result["method"]="joint"
    result.pop("manual")
    v=result["views"][0]
    report=result["linkage"]["views"][0]
    report.update(coefficients={"malar.L":.6,"lower.L":.5},prior_delta={"malar.L":.10})
    parts=linkage.components(H,v)
    local=dict(parts,cheek=parts["cheek"]*.8)
    baseline={"coefficients":{"malar.L":.5,"lower.L":.5},"prior_used":False}
    called=[]
    def prepare(h,b,view,row):
        assert "linkage" not in view and view["motion"]==v["motion"] and view["pose"]==v["pose"]
        called.append(row)
        return object(),None
    def solve(h,b,view,o,profile):
        assert profile=={} and o is not None and "linkage" not in view
        return local,baseline
    monkeypatch.setattr(link_solver,"prepare",prepare)
    monkeypatch.setattr(link_solver,"finish",solve)
    monkeypatch.setattr(review,"render",lambda h,*a,**kw: h.V.tobytes())
    maps=[]
    def paint(base,b,camera,crop,size,delta):
        maps.append((base.V,delta))
        return delta.tobytes()
    monkeypatch.setattr(link_map,"render_map",paint)
    return args,local,called,maps


@pytest.mark.parametrize("heldout",[True,False])
def test_unchanged_evidence_and_same_prior_layer(tmp_path,monkeypatch,heldout):
    args,local,calls,maps=setup_example(tmp_path,monkeypatch)
    original=deepcopy(args["result"])
    photo=deepcopy(args["rows"][0])
    review.write(**args,heldout=heldout)
    card,=read(args["folder"])["cards"]
    personal=card["personal"]
    assert len(calls)==1 and calls[0]==(link_score.masked(photo) if heldout else photo)
    assert photo==args["rows"][0] and original==args["result"]
    assert len(maps)==2
    base,total=maps[0]
    ref,difference=maps[1]
    np.testing.assert_allclose(ref,base+sum(local.values()),atol=1.e-12)
    np.testing.assert_allclose(ref+difference,base+total,atol=1.e-12)
    assert set(personal["regions"])=={"cheek"}
    assert personal["peak_mm"]==pytest.approx(np.linalg.norm(difference,axis=1).max()*10.)
    assert (args["folder"]/personal["image"]).read_bytes()==ref.tobytes()
    assert (args["folder"]/personal["displacement"]).read_bytes()==difference.tobytes()
    assert personal["image"] not in card["snapshot"]
    assert "coefficients" not in personal and "prior_delta" not in personal


@pytest.mark.parametrize("invalid",["missing","tampered","inactive","manual","invalid","no_evidence"])
def test_never_label_an_unverifiable_comparison_as_personal(tmp_path,monkeypatch,invalid):
    args,local,calls,maps=setup_example(tmp_path,monkeypatch)
    meta=args["result"]["linkage"]["views"][0]
    if invalid=="missing":meta.pop("prior_delta")
    if invalid=="tampered":meta["prior_delta"]["malar.L"]=-.14
    if invalid=="inactive":meta["prior_used"]=False
    if invalid=="manual":args["result"].update(method="manual",manual=dict(indices=[],offsets=[]))
    if invalid=="invalid":meta["prior_delta"]["malar.L"]=float("nan")
    if invalid=="no_evidence":monkeypatch.setattr(link_solver,"prepare",lambda *a:(None,"unstable_pose"))
    review.write(**args)
    c,=read(args["folder"])["cards"]
    assert c.get("personal") is None and len(maps)==1
    assert not calls or invalid in ("tampered","invalid")
