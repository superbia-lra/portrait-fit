"""Personal response gains need reproducible local evidence."""
from copy import deepcopy
import json

import pytest

from portrait_fit import link_calibration as calib


def sample(i, gain=1.7, group=None, yaw=0., direction=1.):
    return dict(group=group or f"g{i}", index=i, yaw=yaw, squint=.1, purse=0., jaw=.1,
                oriented=False, smile=.2,
                values={"lower.R":.59*direction,"lower.L":.60*direction,
                        "malar.R":.71*direction,"malar.L":.72*direction},
                raw_gain={"lower.R":gain,"lower.L":gain,"malar.R":gain,"malar.L":gain})


def test_personal_gain_changes_an_observed_pair_without_copying_a_pose():
    high = [sample(1),sample(2,1.78)]
    low = [sample(1,.6),sample(2,.65)]
    q = sample(3,1.45)
    old = deepcopy(q)
    learned = json.loads(json.dumps(calib.learn(high)))
    a = calib.gains(learned,q)
    b = calib.gains(calib.learn(low),q)
    assert a.keys() == q["values"].keys()
    assert 1.<a["lower.R"]<=1.48 and a["lower.R"]==a["lower.L"]
    assert b == {}  # The other subject conflicts with the local direction.
    damp = calib.gains(calib.learn(low),sample(3,.66))
    assert .68<=damp["lower.R"]<1.
    assert q==old


def test_sides_session_boundaries_sign_pose_and_strength_are_checked():
    a,b = sample(1), sample(2)
    profile = calib.learn([a,b])
    assert calib.learn([a,b],exclude="G1")=={}
    assert calib.learn([a,b,b])==profile
    assert calib.learn([a,dict(a,index=5)])=={}
    assert calib.learn([a,dict(b,group="unknown")])=={}
    assert calib.learn([a,sample(2,.42)])=={}
    assert calib.learn([a,sample(2,direction=-1.)])=={}
    for q in [a,dict(a,group="unknown"),sample(3,yaw=-32.),sample(3,direction=-1.),
              dict(sample(3),squint=.92),dict(sample(3),jaw=.87),
              dict(sample(3),values={"lower.R":.0})]:
        assert not calib.gains(profile,q)


def test_no_cross_side_or_missing_response_from_one_sided_observation():
    a,b = sample(1), sample(2)
    for q in (a,b):
        q["values"] = {"lower.R":.45}
        q["raw_gain"] = {"lower.R":1.8}
    assert not calib.learn([a,b])
    profile = calib.learn([dict(a,oriented=True),dict(b,oriented=True)])
    assert not calib.gains(profile,sample(3))
    assert set(calib.gains(profile,dict(sample(3),oriented=True)))=={"lower.R"}


def test_gains_deactivate_on_missing_evidence_and_conflicting_duplicates():
    a,b = sample(1), sample(2)
    assert not calib.learn([a,b,dict(b,group="mislabeled")])
    assert not calib.gains(calib.learn([a,b]),dict(sample(3),values={}))
    assert not calib.gains(calib.learn([a,b]),dict(sample(3),raw_gain={}))


def test_unknown_mirror_conflicting_or_hidden_sides_cannot_gain():
    from portrait_fit import link_solver
    profile = calib.learn([sample(1),sample(2)])
    for weak in (.75,None):
        q=sample(3,1.6)
        if weak is None:
            q["values"].pop("lower.L")
            q["raw_gain"].pop("lower.L")
        else:
            q["raw_gain"]["lower.L"]=weak
        changes=calib.gains(profile,q)
        assert "lower.R" not in changes and "lower.L" not in changes
        _,d,_=link_solver._linked(q,dict(calibration=profile))
        assert "lower.R" not in d and "lower.L" not in d


def test_unknown_mirror_both_sides_use_same_relative_prior_gain():
    from portrait_fit import link_solver
    profile = calib.learn([sample(1),sample(2)])
    q = sample(3,1.64)
    q["raw_gain"]["lower.L"]=1.23
    base,_,_ = link_solver._linked(q,{})
    fitted,changes,_ = link_solver._linked(q,dict(calibration=profile))
    assert "lower.R" in changes
    assert fitted["lower.R"]/base["lower.R"] == pytest.approx(fitted["lower.L"]/base["lower.L"])
