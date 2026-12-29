"""Automatic selection never inspects held-out observations."""
from copy import deepcopy
import json
import numpy as np
import pytest
from portrait_fit.head import load_head
from test_fit import observations


def test_coarse_layer_only_has_explicit_macro_controls():
    from portrait_fit.strategy import choose, MACRO
    h=load_head()
    rows, _=observations(h)
    before=deepcopy(rows)
    result=choose(rows,head=h,timeout=45.)
    assert rows == before
    json.dumps(result,allow_nan=False)
    assert result["converged"] and result["method"]=="joint"
    baseline=result["coarse"]
    assert baseline["converged"] and baseline["method"]=="macro8"
    assert len(baseline["beta"])==len(h.dV)
    assert set(baseline["controls"])==set(MACRO)
    assert np.any(np.abs(baseline["beta"])>.01)
    assert np.all(np.array(baseline["beta"])[[k not in MACRO for k in h.shape_names]]==0.)
    assert len(baseline["views"])==len(result["views"])==3
    assert not result["selection"]["fallback"]


def test_failed_full_fit_can_only_fall_back_to_a_checked_coarse_solution(monkeypatch):
    from portrait_fit import strategy
    h=load_head()
    rows, _=observations(h)
    real = strategy.fit
    def fail_full(rows, *, head, **opts):
        if len(head.dV)==len(h.dV):
            return dict(method="failed",beta=None,views=[],converged=False,
                        diagnostics={"reason":"no_converged_branch"})
        return real(rows,head=head,**opts)
    monkeypatch.setattr(strategy,"fit",fail_full)
    result=strategy.choose(rows,head=h,timeout=45.)
    assert result["method"]=="macro8" and result["selection"]["fallback"]
    assert result["selection"]["full_diagnostics"]["reason"]=="no_converged_branch"
    assert result["converged"] and len(result["beta"])==len(h.dV)
    assert all(x==0 for x in h.surface_issues(h.deform(result["beta"])).values())
    failed=strategy.choose([],head=h,timeout=3.)
    assert not failed["converged"] and failed["beta"] is None
    assert not strategy.choose(rows,head=h,timeout=0.)["converged"]


def test_simple_comparison_keeps_held_out_points_separate():
    from portrait_fit.strategy import comparison
    from portrait_fit.fit import fit
    from portrait_fit.evidence import CHECK_ROLES
    h=load_head()
    rows,cameras=observations(h)
    result=fit(rows,head=h,cameras=cameras)
    baseline=deepcopy(result)
    baseline["beta"]=np.zeros(len(h.dV)).tolist()
    with pytest.raises(ValueError):
        comparison(h,rows,baseline,result,check=True)
    normal=comparison(h,rows,baseline,result,check=False)
    assert [r["index"] for r in normal]==[0,1,2]
    assert all(r["all"]["common"]>0 for r in normal)
    for sol in (baseline,result):
        for view in sol["views"]:
            view["used_ids"]=[33,263,133,362]
    verified=comparison(h,rows,baseline,result,check=True)
    assert all(set(r["regions"])==set(CHECK_ROLES) for r in verified)

