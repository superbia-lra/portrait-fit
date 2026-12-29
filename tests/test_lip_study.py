"""Optional lip border trials lock the mouth opening and eye corners."""
import numpy as np
import pytest
from dataclasses import replace

from portrait_fit import cli, store, workflow
from portrait_fit.traits import lip
from portrait_fit.head import load_head
from portrait_fit.detail_guard import _LIPS
from test_detail import fixture
from test_tissue_workflow import begin, no_raster


def test_field_only_moves_outer_lip_bindings():
    h=load_head()
    d=lip.field(h)
    ids=np.isin(h.ids,[0,17,37,267,39,269,40,270,84,314])
    assert np.max(abs(d))==pytest.approx(1.)
    assert not d[sum(_LIPS,[])].any() and not d[:,[0,2]].any()
    assert not h.anchors(d)[~ids].any()
    assert h.anchors(d)[h.ids==0,1]>.65 and h.anchors(d)[h.ids==17,1]<-.65
    assert np.count_nonzero(d)<450


@pytest.mark.parametrize("amount",[-.12,.12])
def test_match_repeated_signal_without_overshoot(amount):
    h=load_head()
    rows,beta,views=fixture(h,h.anchors(amount*lip.field(h)),(0,-14,16))
    r,d=lip.propose(h,rows,beta,views)
    assert r["applied"] and np.sign(r["coefficient_cm"])==np.sign(amount)
    assert np.isfinite(d).all() and 0. < np.max(abs(d)) <= .085
    assert all(v["after_error"]<v["before_error"] for v in r["values"])
    for v in views:
        assert not any(h.surface_issues(h.deform(beta,v["expression"])+d).values())


@pytest.mark.parametrize("defect",["copies","unknown","one","no_seam","angle","outlier","opposite","blocked"])
def test_abstain_in_weak_or_unsafe_cases(defect,monkeypatch):
    h=load_head()
    rows,beta,views=fixture(h,h.anchors(-.14*lip.field(h)),(0,-14,16))
    if defect=="copies":
        for row in rows:row["sha256"]="same"
    if defect in {"unknown","one"}:
        for row in rows:row["group"]="" if defect=="unknown" else "one"
    if defect=="no_seam":
        for row in rows:row["weights"][13]=0.
    if defect=="angle":
        rows,beta,views=fixture(h,h.anchors(-.14*lip.field(h)),(45,-45,0))
    if defect=="outlier":
        for v in views:v["large_residual_ids"]=[17]
    if defect=="opposite":
        other=fixture(h,h.anchors(.14*lip.field(h)),(0,-14,16))[0]
        rows[0]=other[0]
    if defect=="blocked":
        monkeypatch.setattr(lip.tissue_guard,"safe_step",lambda *a,**k:False)
    result,d=lip.propose(h,rows,beta,views)
    assert not result["applied"] and d is None


def test_preview_writes_nothing_to_legacy_project(tmp_path,monkeypatch):
    root,v=begin(tmp_path,monkeypatch,v02=True)
    state=store.state(root)
    params=cli._parse(["traits","--project",str(root),"--out",str(tmp_path/"out"),"--lip-study"])
    assert params.lip_study
    report,d=lip.study(v)
    assert d is None and report["reason"]=="unsupported"
    assert store.state(root)==state


def test_probe_decline_makes_no_blender_copy(tmp_path,monkeypatch):
    root,v=begin(tmp_path,monkeypatch,v02=False)
    args=cli._parse(["traits","--project",str(root),"--out",str(tmp_path/"audit"),"--lip-study"])
    live=store.state(root)
    monkeypatch.setattr(cli,"_active_lab",lambda *a:True)
    monkeypatch.setattr(cli,"_probe_blender",lambda b:("5.3.1",None))
    monkeypatch.setattr(lip,"save_trial",lambda *a:pytest.fail("declined trial wrote a file"))
    out=cli._dispatch(args,None,"never launch")
    assert not out["lip_proposed"] and "lip_copy" not in out
    assert set(f.name for f in (tmp_path/"audit").iterdir())=={"traits.json","index.html"}
    assert "保持原唇形" in (tmp_path/"audit/index.html").read_text(encoding="utf8")
    assert store.state(root)==live


def test_protected_lateral_sign_conflict_suppresses_central_gain():
    samples=[dict(first=np.array([18.,27.,26.]),ref=np.array([20.,27.,26.]),
                  read=lambda amount:np.array([19.,28.,27.]),index=i,group=g)
             for i,g in enumerate(("one","two"))]
    assert lip._trial(samples,["one","two"],.05) is None
