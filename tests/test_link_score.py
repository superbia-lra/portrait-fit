"""A held-out point cannot influence its own lineup, calibration or fallback."""
from copy import deepcopy
import json

import numpy as np
import pytest
from portrait_fit import link_basis, linkage, link_score as score, store
from portrait_fit.head import load_head
from test_link_solver import make


def inputs():
    h = load_head()
    dirs = link_basis.directions(h,np.zeros(len(h.dV)),h.V)
    target = h.anchors(dirs["lower.R"]*.77 + dirs["upper.L"]*(-.5) +
                       dirs["buccal.R"]*.6 + dirs["alar.L"]*.45 + dirs["lowerLip"]*.72)
    rows,result = make(h,target)
    rows[0].update(raw_xy=deepcopy(rows[0]["xy"]),option={})
    linkage.apply(h,rows,result)
    return h,rows,result


def test_all_28_probes_are_denied_even_to_initializer_and_gaze():
    h,rows,result = inputs()
    assert len(set(score.IDS))==len(score.IDS)==28
    assert set(score.IDS)<=set(h.ids)
    row = rows[0]
    first = score.masked(row)
    for i in score.IDS:
        row["xy"][i]=[12345.,-4567.]
        row["raw_xy"][i]=[7777.,8888.]
        row["weights"][i]=0.
    assert score.masked(row)==first
    assert all(first["weights"][i]==0 and first["xy"][i]==first["raw_xy"][i]==[0.,0.]
               for i in score.IDS)
    assert "path" not in first and "option" not in first


def test_probe_perturbation_cannot_change_a_fitted_snapshot():
    h,rows,result = inputs()
    snapshots = deepcopy((rows,result))
    trial, a = score.evaluate(h,result,rows,["fresh"])
    assert (rows,result)==snapshots
    view = trial["views"][0]
    assert set(view["used_ids"]).isdisjoint(score.IDS)
    assert a["views"][0]["status"] == "ok"
    assert a["summary"]["all"]["groups"]==1 and a["summary"]["all"]["lost"]==0
    assert a["summary"]["all"]["common"]>17
    assert a["summary"]["all"]["candidate"]["mean_pct"] < a["summary"]["all"]["base"]["mean_pct"]
    for i in score.IDS:
        rows[0]["xy"][i] = [210.,320.]
        rows[0]["raw_xy"][i] = [210.,320.]
    changed, b = score.evaluate(h,result,rows,["fresh"])
    assert changed["views"] == trial["views"]
    assert changed["linkage"] == trial["linkage"]
    assert a["summary"] != b["summary"]


def test_nonfresh_missing_and_failed_views_do_not_vote(tmp_path):
    h,rows,result = inputs()
    bad = dict(rows[0], status="skip",reason="no_face")
    doc, stats = score.evaluate(h,result,rows+[bad],["recheck","fresh"])
    assert not doc["views"]
    assert [q["status"] for q in stats["views"]] == ["recheck","no_face"]
    assert stats["summary"]["all"]["groups"]==0
    score.write(tmp_path,h,result,rows,["unverified"])
    assert store.load(tmp_path/"expression-metrics.json")["summary"]["all"]["groups"]==0
    assert (tmp_path/"linkage.html").exists()


def test_group_weight_does_not_depend_on_burst_size():
    h,rows,result = inputs()
    _, first = score.evaluate(h,result,rows,["fresh"])
    a = first["views"][0]
    b = deepcopy(a)
    b["group"]="another-day"
    b["scores"]["all"]["base"]["mean_pct"]=42.
    assert score.summary([a,b])["all"]["base"] == score.summary([a,b,b,b])["all"]["base"]


def test_visibility_loss_is_explicit_and_zero_change_counts_as_tie():
    old = {i:1. for i in score.IDS}
    new = dict(old)
    new.pop(score.IDS[0])
    f = score.scores(old,new,100.)["all"]
    assert f["common"] == len(old)-1
    assert f["lost"]==[score.IDS[0]] and f["gained"]==[]
    assert f["candidate"]==f["base"]
