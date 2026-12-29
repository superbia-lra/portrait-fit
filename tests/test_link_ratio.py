"""A stable ratio of concurrent actions is weaker evidence than a smile slope."""
from copy import deepcopy

from portrait_fit import link_prior as p


def record(i, low, high, yaw=0.):
    values = {k+"."+s:x for k,x in (("lower",low), ("malar",high)) for s in "RL"}
    return dict(index=i,group=str(i),values=values,jaw=.1,yaw=yaw,squint=.1,purse=0.,smile=.3)


def test_leave_one_group_out_and_swap_subject():
    a = [record(1,.4,.8), record(2,.3,.6)]
    b = [record(1,.8,.4), record(2,.6,.3)]
    q = record(3,.5,.5)
    assert p.ratios(a,exclude="1") == {}
    assert p.ratios(a+[a[0]]) == p.ratios(a)
    assert p.ratios(a+[dict(a[0],index=4)]) == p.ratios(a)
    assert p.ratios(a+[q],exclude="3") == p.ratios(a)
    for examples, direction in ((a,1.),(b,-1.)):
        profile = p.ratios(examples)
        copy = deepcopy((profile,q))
        values = p.balance(profile,q)
        assert 0. < direction*(values["malar.R"]-.5) <= .05
        assert 0. > direction*(values["lower.L"]-.5) >= -.05
        assert values["malar.R"] == values["malar.L"]
        assert (profile,q) == copy


def test_suppress_inconsistent_missing_or_ineligible():
    a = record(1,.4,.8)
    b = record(2,.3,.6)
    q = record(3,.5,.5)
    for r in [record(2,-.4,.8), record(2,.8,.4), record(2,.01,.02),
              dict(b,group="unknown"), dict(b,group="1"), dict(b,index=1), dict(b,yaw=49.)]:
        assert p.ratios([a,r]) == {}
    profile = p.ratios([a,b])
    for r in [dict(q,group="unknown"),dict(q,group="1"),dict(q,jaw=.9),
              record(3,.4,-.6),record(3,0.,.6),record(3,-.4,-.6),
              dict(q,values={"lower.R":.5,"malar.R":.5})]:
        assert p.balance(profile,r) == r["values"]

def test_ratios_require_two_locally_applicable_sessions():
    a = record(1,.4,.8,yaw=-26.)
    b = record(2,.3,.6,yaw=-30.)
    q = record(3,.5,.5,yaw=30.)
    assert p.balance(p.ratios([a,b]),q) == q["values"]
    q["yaw"]=-26.
    assert p.balance(p.ratios([a,b]),q) != q["values"]
    q["jaw"]=.35
    assert p.balance(p.ratios([a,b]),q) == q["values"]
