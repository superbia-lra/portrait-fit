"""Same-camera visual comparison is a separate artifact from independent scores."""
from pathlib import Path
import json
import re
import numpy as np
import pytest
from test_review import H, demo
from portrait_fit import pair, store, workflow
from test_session import sample, fake_scene


def test_mid_pose_is_symmetric_valid_and_averages_expression(tmp_path):
    a,_=demo(tmp_path)
    angle=np.radians(16.)
    co,si=np.cos(angle),np.sin(angle)
    b=dict(a,t=[2,0,66], expression=[.2]*len(H.dE),
           R=(np.array([[co,0,si],[0,1,0],[-si,0,co]])@a["R"]).tolist())
    h=pair.shared_pose(a,b)
    rev=pair.shared_pose(b,a)
    for key in ("K","t","R","expression"):
        assert np.allclose(h[key],rev[key])
    assert np.allclose(h["t"],[1,0,64])
    assert np.allclose(h["expression"],.1)
    assert np.isclose(h["R"][0,0],np.cos(angle/2))
    assert np.isclose(np.linalg.det(h["R"]),1.)
    assert np.allclose(h["R"].T@h["R"],np.eye(3))
    with pytest.raises(ValueError):
        pair.shared_pose(a,dict(a,R=np.eye(3).tolist()))


def test_render_same_camera_lighting_expression_crop_and_hide_scores(tmp_path,monkeypatch):
    a,r=demo(tmp_path)
    b=dict(a,expression=[.1]*len(H.dE),t=[0.,0.,64])
    calls=[]
    def render(head,beta,view,crop,res):
        calls.append((view,crop,res,float(beta[0])))
        return b"png"
    monkeypatch.setattr(pair,"render",render)
    folder=tmp_path/"proof"
    zero=np.zeros(len(H.dV))
    n=pair.write_pair(folder,["v001","v002"],[r],[(H,zero,[a]),(H,zero+.05,[b])])
    assert n==1 and len(calls)==2
    assert calls[0][0] is calls[1][0] and calls[0][1] is calls[1][1]
    assert calls[0][3]==0 and calls[1][3]==.05
    assert np.allclose(calls[0][0]["expression"],.05)
    html=(folder/"pair.html").read_text(encoding="utf8")
    data=json.loads(re.search('id="dataset">(.*?)</script>',html,re.S)[1])
    assert data["versions"]==["v001","v002"]
    assert data["cards"][0]["ref"].endswith("proof%2001.png")
    assert "median_px" not in html and "innerHTML" not in html and "localStorage" not in html
    assert "https://" not in html and str(tmp_path) not in html
    assert "connect-src 'none'" in html
    assert len(list(folder.glob("*.png")))==2
    Path(r["path"]).write_bytes(b"replaced")
    assert not pair.write_pair(tmp_path/"missing",["v001","v002"],[r],[(H,zero,[a]),(H,zero,[b])])
    assert not (tmp_path/"missing"/"pair.html").exists()


def test_pair_is_opt_in_compare_only_never_changes_pointers(tmp_path):
    _,rows=sample(tmp_path)
    root=tmp_path/"project"
    original=workflow.build(root,rows,None,scene_fn=fake_scene)
    candidate=workflow.revise(root,rows,None,scene_fn=fake_scene)
    assert not list(root.rglob("pair.html"))
    prior=store.digest(root/"project.json")
    folder=workflow.check(root,rows,version=candidate.name,compare_to=original.name)
    assert store.load(folder/"result.json")["paired_views"]==1
    assert (folder/"review"/"pair.html").is_file()
    assert store.digest(root/"project.json")==prior
    assert not store.state(root)["adopted"]
    assert store.version(root)==original

