"""Conservative full-frame misses. Never use a single positive crop as evidence."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from portrait_fit import cli, recovery


def test_cli_flag_new_only():
    request=cli._parse(["new","--small-faces","--project","project","--photos","folder"])
    assert request.small_faces
    with pytest.raises(cli.UsageError):
        cli._parse(["check","--small-faces","--project","project","--photos","folder"])


def test_windows_must_agree_at_different_scales_and_be_small():
    def sample(x,y,side,w=120,h=145):
        return ((x,y,side,side),np.array([490.,245.,w,h]))
    ok=[sample(170,0,550),sample(220,0,550),sample(300,60,400)]
    assert recovery.consensus(ok,1000,1000) in [item[0] for item in ok]
    assert recovery.consensus(ok[:2],1000,1000) is None
    assert recovery.consensus(ok[:2]+[sample(210,60,550)],1000,1000) is None
    assert recovery.consensus(ok,420,420) is None
    assert recovery.consensus(ok+[((0,0,400,400),np.array([125.,125.,119.,142.]))],1000,1000) is None
    assert recovery.consensus(ok+[sample(200,60,400,200,148)],1000,1000) is None


def test_multiple_or_inconsistent_locations_do_not_fall_back_to_first_hit():
    rgb=np.zeros((800,700,3),dtype=np.uint8)
    def many(a):
        return [[1],[1]]
    assert recovery.locate(rgb,many)==(None,"multiple_faces")
    assert recovery.locate(rgb,lambda a:[])==(None,"no_face")


def test_valid_recovery_preserves_frame_coordinates_metadata_and_explicit_roi(tmp_path,monkeypatch):
    model=tmp_path/"test.task"
    model.write_bytes(b"test")
    monkeypatch.setattr(recovery,"MODEL_SHA256",sha256(b"test").hexdigest())
    p=tmp_path/"本机 小脸.png"
    Image.new("RGB",(880,1200),"grey").save(p)
    row=dict(status="skip",reason="no_face",sha256=sha256(p.read_bytes()).hexdigest(),
             pixel_hash="hash",path=str(p),width=880,height=1200,option=dict(
             group="day a",roi=[0,0,880,1200],mirror=True,sparse=False,corrections={},exclude=[]))
    @contextmanager
    def stub(blob):
        yield lambda a: []
    monkeypatch.setattr(recovery,"_detector",stub)
    monkeypatch.setattr(recovery,"locate",lambda rgb, detector: ((250,170,400,550),"stable"))
    def again(paths,model_path,options):
        m=options[Path(paths[0]).resolve()]
        assert m["roi"]==[230,170,400,550] and m["group"]=="day a" and m["mirror"] is True
        return [dict(row,status="ok",reason="",option=m,xy=[[330.,291.]])]
    monkeypatch.setattr(recovery,"observe",again)
    inputs=[row,dict(row,option=dict(row["option"],roi=[10,30,500,600])),dict(row,reason="multiple_faces")]
    found=recovery.retry(inputs,model)
    assert found[0]["source"]=="detector_window" and found[0]["status"]=="ok"
    assert found[0]["xy"]==[[330.,291.]] and found[0]["sha256"]==row["sha256"]
    assert found[1:]==inputs[1:] and row["status"]=="skip"
    p.write_bytes(b"different")
    assert recovery.retry([row],model)[0]["status"]!="ok"


def test_success_suppresses_identical_failed_alias_without_inference():
    template=dict(pixel_hash="hash",sha256="a",width=800,height=800,option=dict(
        roi=[0,0,800,800],sparse=False),path="one.jpg")
    a=dict(template,status="ok")
    bad=dict(template,status="skip",reason="no_face",path="alias.jpg")
    assert recovery.retry([a,bad],None)[1]["status"]!="ok"

