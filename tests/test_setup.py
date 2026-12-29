"""Offline validation of the dependency bootstrap. No downloads or global changes."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import pytest


def test_verification_only_never_provisions_missing_files(tmp_path):
    import prepare_runtime as setup
    lab=tmp_path/"missing folder"
    with pytest.raises((ValueError,FileNotFoundError)):
        setup.check(lab,None)
    assert not lab.exists()


def test_wrong_weight_file_is_preserved_and_refused(tmp_path):
    import prepare_runtime as setup
    p=tmp_path/"assets"/"face_landmarker.task"
    p.parent.mkdir()
    p.write_bytes(b"unrelated data")
    with pytest.raises(ValueError,match="SHA"):
        setup.ensure_model(tmp_path,None,offline=False)
    assert p.read_bytes()==b"unrelated data"


def test_offline_verification_before_install_and_no_overwrite(tmp_path,monkeypatch):
    import prepare_runtime as setup
    source=tmp_path/"supplied.task"
    source.write_bytes(b"example")
    lab=tmp_path/"案例"
    with pytest.raises(ValueError):
        setup.ensure_model(lab,source,offline=True)
    assert not (lab/"assets"/"face_landmarker.task").exists()
    monkeypatch.setattr(setup,"EXPECTED",hashlib.sha256(b"example").hexdigest())
    target=setup.ensure_model(lab,source,offline=True)
    assert target.read_bytes()==source.read_bytes()
    assert setup.ensure_model(lab,None,offline=True)==target
    assert setup.venv_python(lab).is_relative_to(lab/"venv")
    absent=tmp_path/"absent"
    with pytest.raises(FileNotFoundError):
        setup.ensure_model(absent,None,offline=True)
    assert not absent.exists()


def test_config_is_repeatable_and_does_not_redirect_existing_copy(tmp_path):
    import prepare_runtime as setup
    root=tmp_path/"portrait-fit"
    root.mkdir()
    lab=tmp_path/"Lab"
    blender=tmp_path/"Blender"/"blender.exe"
    setup.configure(root,lab,blender)
    before=(root/"runtime.json").read_bytes()
    assert json.loads(before)==dict(lab=str(lab.resolve()),blender=str(blender.resolve()))
    setup.configure(root,lab,blender)
    with pytest.raises(FileExistsError):
        setup.configure(root,tmp_path/"other",blender)
    assert before==(root/"runtime.json").read_bytes()


def test_weight_manifest_matches_detector():
    import prepare_runtime as setup
    from portrait_fit.observe import MODEL_SHA256
    assert setup.EXPECTED==MODEL_SHA256
    assert setup.URL.startswith("https://storage.googleapis.com/mediapipe-models/")

