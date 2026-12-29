"""Out-of-family observations, cross-talk and unchanged-base invariants."""
from copy import deepcopy
import json

import numpy as np
import pytest

from portrait_fit.head import load_head
from portrait_fit import detail, linkage, link_basis, link_guard, soft
from test_detail import fixture


@pytest.fixture(scope="module")
def h():
    return load_head()


def make(h, target, yaws=(0,)):
    rows, b, vs = fixture(h, target, yaws)
    result = dict(method="joint", beta=b.tolist(), views=vs, base_views=deepcopy(vs),
                  detail=dict(schema=detail._VERSION, topology=h.fingerprint, indices=[], offsets=[]),
                  tissue=dict(schema=soft._SCHEMA, topology=h.fingerprint, parts={}, applied=False,
                              regions={z:dict(peak_mm=0.) for z in soft.ZONES}, skipped={}))
    return rows, result


def solve(h, rows, result):
    old = deepcopy(result)
    original = deepcopy(rows)
    updated = linkage.apply(h, rows, result)
    assert rows == original
    assert updated is result
    linkage.validate(h, json.loads(json.dumps(result, allow_nan=False)))
    doc = deepcopy(result)
    del doc["linkage"]
    for view in doc["views"]:
        view.pop("linkage", None)
    assert doc == old
    assert all(link_guard.safe(h, result["beta"], v, linkage.components(h,v))
               for v in result["views"] if "linkage" in v)
    with pytest.raises(ValueError):
        linkage.apply(h, rows, result)
    return result["linkage"]


@pytest.mark.parametrize("kind", ["zero","rigid","single","manual","unknown","occluded","large","angle","conflict"])
def test_refuse_without_local_evidence(h, kind):
    target = np.zeros_like(h.L)
    if kind == "single":
        target[h.ids==145,1] = .10
    if kind not in ("zero","single","rigid"):
        target[h.roles=="lid",1] = .07
    rows, result = make(h, target, (45 if kind=="angle" else 0,))
    if kind == "rigid":
        xy = np.array(rows[0]["xy"])
        rows[0]["xy"] = (xy*1.006 + 4.3 + xy[:,::-1]*[.012,-.012]).tolist()
    if kind == "manual": rows[0]["source"] = "manual_sparse"
    if kind == "unknown": rows[0]["source"] = "other"
    if kind == "occluded":
        for i in h.ids[h.roles=="lid"]:
            rows[0]["weights"][i] = 0.
    if kind == "large":
        result["views"][0]["large_residual_ids"] = h.ids[h.roles=="lid"].tolist()
    if kind == "conflict": result["tissue"]["skipped"] = {"0":"source_conflict"}
    report = solve(h, rows, result)
    assert not report["applied"]
    assert not report["views"][0]["prior_used"]


@pytest.mark.parametrize("kind,region", [("upper","eyes"),("lower","eyes"),("alar","fold"),
                                         ("malar","cheek"),("buccal","cheek"),
                                         ("rise","mouth"),("width","mouth")])
@pytest.mark.parametrize("direction", [1.,-1.])
def test_both_directions_recover_without_mirroring(h, kind, region, direction):
    fields = link_basis.directions(h, np.zeros(len(h.dV)), h.V)
    target = direction*.68*h.anchors(fields[kind+".R"])
    rows, result = make(h,target)
    info = solve(h,rows,result)["views"][0]
    assert info["regions"][region]["applied"], info
    d = linkage.offset(h,result["views"][0])
    assert not d[h.V[:,0]>.1].any()
    assert np.linalg.norm(target-h.anchors(d)) < np.linalg.norm(target)*.93

@pytest.mark.parametrize("mode,ids", [("upperLip", (0,37,267)), ("lowerLip", (17,84,314))])
def test_lip_roll_has_independent_evidence_and_frozen_seam(h,mode,ids):
    from portrait_fit.detail_guard import _LIPS
    d = link_basis.directions(h,np.zeros(len(h.dV)),h.V)[mode]
    rows, result = make(h,h.anchors(d)*(-.8 if mode=="upperLip" else .8))
    rep = solve(h,rows,result)["views"][0]
    assert mode in rep["coefficients"]
    assert not linkage.offset(h,result["views"][0])[_LIPS[0]+_LIPS[1]].any()
    rows, result = make(h,h.anchors(d)*.7)
    rows[0]["weights"][ids[0]]=0.
    assert mode not in solve(h,rows,result)["views"][0].get("coefficients",{})

@pytest.mark.parametrize("bad", [0,37,267])
def test_symmetric_roll_needs_all_three_points(h,bad):
    d = link_basis.directions(h,np.zeros(len(h.dV)),h.V)["upperLip"]
    rows,result = make(h,h.anchors(d)*.9)
    rows[0]["weights"][bad]=0.
    assert "upperLip" not in solve(h,rows,result)["views"][0].get("coefficients",{})


def test_discarded_cheek_has_no_hidden_effect_on_lower_lids(h,monkeypatch):
    from portrait_fit import link_solver as ls
    fields = link_basis.directions(h,np.zeros(len(h.dV)),h.V)
    d = .44*fields["lower.R"] + .91*fields["malar.R"]
    rows, result = make(h,h.anchors(d))
    view, beta = result["views"][0],result["beta"]
    obs, _ = ls.prepare(h,beta,view,rows[0])
    assert {"lower.R","malar.R"} <= obs.record["values"].keys()
    old = link_guard.safe
    monkeypatch.setattr(link_guard,"safe",lambda h,b,v,parts: "cheek" not in parts and old(h,b,v,parts))
    out, rep = ls.finish(h,beta,view,obs,{})
    single, base = ls.finish(h,beta,view,obs,{},independent=True)
    assert out.keys()==single.keys()=={"eyes"}
    assert not rep["joint_edges"] and rep["regions"]["cheek"]["reason"]=="guard_rejected"
    assert np.array_equal(out["eyes"],single["eyes"])


def test_prior_must_beat_actual_fallback_not_just_uncorrected_mesh(h):
    from portrait_fit import link_solver as ls
    fields = link_basis.directions(h,np.zeros(len(h.dV)),h.V)
    rows, result = make(h,2.2*h.anchors(fields["alar.R"]+fields["alar.L"]))
    view,beta = result["views"][0],result["beta"]
    obs,_ = ls.prepare(h,beta,view,rows[0])
    profile = ls.learn([dict(obs.record,index=i,group=f"g{i}") for i in (1,2)])
    assert profile["calibration"]
    plain,old = ls.finish(h,beta,view,obs,{})
    fitted,now = ls.finish(h,beta,view,obs,profile)
    assert now["regions"]["fold"]["after_px"]<=old["regions"]["fold"]["after_px"]+1.e-9
    if not now["prior_used"]:
        assert not now["prior_delta"] and np.array_equal(plain["fold"],fitted["fold"])
    else:
        for key,dx in now["prior_delta"].items():
            assert dx==pytest.approx(now["coefficients"][key]-old["coefficients"][key])


def test_dropped_zone_cannot_teach_its_gain_to_another_session(h,monkeypatch):
    d=link_basis.directions(h,np.zeros(len(h.dV)),h.V)
    rows,result=make(h,1.7*h.anchors(d["lower.R"]+d["lower.L"]),(0,2,4))
    old=link_guard.safe
    monkeypatch.setattr(link_guard,"safe",lambda h,b,v,z:"eyes" not in z and old(h,b,v,z))
    info=solve(h,rows,result)
    assert not info["applied"]
    assert not any(info["profile"].values())
    assert all(not r["prior_used"] for r in info["views"])
