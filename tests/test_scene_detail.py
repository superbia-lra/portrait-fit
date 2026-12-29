"""Scene-level identity detail, editable deltas and per-photo gaze."""
import json
import subprocess
from time import monotonic

import numpy as np
import pytest

from portrait_fit.manual import extract
from portrait_fit.scene import _archive, _run, stage_scene
from portrait_fit.store import digest
from test_scene import BLENDER, example


FRONT = [[0., 0., 1.], [0., 0., 1.]]
GAZE = [[.28, 0., .96], [0., -.28, .96]]


def layers():
    h, beta, views, rows = example()
    views[0]["gaze"] = GAZE
    views[1]["gaze"] = None
    detail = np.zeros_like(h.V)
    manual = np.zeros_like(h.V)
    detail[0, 2] = .012
    manual[0, 2] = -.003
    manual[1, 1] = .005
    return h, beta, views, rows, detail, manual


def test_archive_keeps_detail_separate_from_manual_and_gaze(tmp_path):
    h, beta, views, rows, detail, manual = layers()
    _, meta = _archive(tmp_path, h, beta, views, rows, "layers", 96,
                       manual=manual, detail=detail, likeness=True)
    with np.load(tmp_path / "geometry.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["V"], h.V)
        np.testing.assert_array_equal(data["neutral"], h.deform(beta) + detail)
        np.testing.assert_array_equal(data["detail"], detail)
        np.testing.assert_array_equal(data["manual"], manual)
        np.testing.assert_array_equal(data["eye_centers"], h.eye_centers(beta))
    assert meta["likeness"] and meta["manual_mask"] == [0, 1]
    assert meta["locked_regions"] == ["manual"]
    assert meta["views"][0]["gaze"] == GAZE
    assert meta["views"][1]["gaze"] == FRONT
    assert views[1]["gaze"] is None


def test_detail_alone_is_not_a_manual_edit(tmp_path):
    h, beta, views, rows, detail, _ = layers()
    _, meta = _archive(tmp_path, h, beta, views, rows, "auto", 96, detail=detail)
    assert not meta["locked_regions"] and meta["manual_mask"] is None


def test_detail_archive_does_not_partially_replace_a_prior_scene(tmp_path):
    saved = tmp_path / "scene.json"
    saved.write_bytes(b"work in progress")
    h, beta, views, rows, detail, manual = layers()
    with pytest.raises(FileExistsError):
        _archive(tmp_path, h, beta, views, rows, "collision", 96, manual, detail)
    assert saved.read_bytes() == b"work in progress"
    assert not (tmp_path / "geometry.npz").exists()


@pytest.mark.parametrize("likeness", [False, True])
def test_standalone_scene_uses_requested_brow_guide_on_final_surface(tmp_path, monkeypatch, likeness):
    from portrait_fit import appearance
    h, beta, views, rows, detail, manual = layers()
    for view in views:
        view["yaw"] = 0.
        rows[view["index"]]["xy"] = np.zeros((478, 2))
    chosen = []

    def guide(new):
        def build(actual, coeffs, views, rows):
            chosen.append(new)
            np.testing.assert_allclose(actual.deform(coeffs), h.deform(beta) + detail + manual)
            return dict(V=np.eye(3), F=np.array([[0, 1, 2]]), views=1)
        return build

    monkeypatch.setattr(appearance, "old_brows", guide(False))
    monkeypatch.setattr(appearance, "brows", guide(True))
    _, meta = _archive(tmp_path, h, beta, views, rows, "brow", 96, manual, detail, likeness)
    assert chosen == [likeness]
    assert meta["brows_sha256"] == digest(tmp_path / "brows.npz")


@pytest.mark.parametrize("bad", [[[0., 0., 1.]], [[0., 0., 0.]] * 2,
                                 [[0., 0., 2.]] * 2, [[np.nan, 0., 1.]] * 2])
def test_reject_unusable_gaze_before_writing(tmp_path, bad):
    h, beta, views, rows = example()
    views[0]["gaze"] = bad
    with pytest.raises(ValueError, match="视线"):
        stage_scene(tmp_path, h, beta, views, rows, "invalid", None)
    assert not (tmp_path / "scene-data").exists()


@pytest.mark.parametrize("bad", ["width", "nonfinite", "collapsed"])
def test_reject_invalid_detail_before_writing(tmp_path, bad):
    h, beta, views, rows = example()
    detail = np.zeros_like(h.V)
    if bad == "width":
        detail = detail[:, :2]
    elif bad == "nonfinite":
        detail[0, 0] = np.inf
    else:
        detail = -h.deform(beta)
    with pytest.raises(ValueError, match="精修"):
        stage_scene(tmp_path, h, beta, views, rows, "invalid", None, detail=detail)
    assert not (tmp_path / "scene-data").exists()


@pytest.mark.skipif(not BLENDER.is_file(), reason="Blender 5.3.1 unavailable")
def test_blender_detail_reset_gaze_isolation_and_edit_capture(tmp_path):
    h, beta, views, rows, detail, manual = layers()
    views[0]["pose"]=dict(schema="view-1",topology=h.fingerprint,areas=["lips"],
                          indices=[474],offsets=[[0.,.009,0.]])
    stage_scene(tmp_path, h, beta, views, rows, "layers", BLENDER, resolution=96,
                manual=manual, detail=detail, likeness=True)
    proof = json.loads((tmp_path / "reopen.json").read_text(encoding="utf8"))
    assert proof["detail_reset_roundtrip"] and proof["manual_reset_roundtrip"]
    assert [s.get("view_action",False) for s in proof["sequence"]]==[True,False,True,False]
    assert proof["shape_keys"] == 4 + len(h.dV) + len(h.dE)
    assert proof["max_projection_error_px"] <= .25
    for entry, expected in zip(proof["sequence"], [GAZE, FRONT, GAZE, FRONT], strict=True):
        np.testing.assert_allclose(entry["gaze"], expected, rtol=0., atol=4e-6)
    source = tmp_path / "head.blend"
    observed, adjust = extract(tmp_path, source, BLENDER, timeout=90)
    np.testing.assert_allclose(observed, manual, atol=2e-6)
    assert not np.any(adjust)

    # Capture must fail if a temporary comparison has been left active.
    copy = tmp_path / "comparison.blend"
    code = """
import bpy, sys
source, copy = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.open_mainfile(filepath=source, load_ui=False, use_scripts=False)
keys = bpy.data.objects['Head · 中性头模'].data.shape_keys.key_blocks
keys['Detail · 回到精修前'].value = 1.
bpy.ops.wm.save_as_mainfile(filepath=copy, compress=True)
"""
    subprocess.run([str(BLENDER), "--background", "--factory-startup", "--disable-autoexec",
                    "--python-exit-code", "1", "--python-expr", code, "--", str(source), str(copy)],
                   check=True, capture_output=True, timeout=90)
    with pytest.raises(ValueError, match="无法验证"):
        extract(tmp_path, copy, BLENDER, timeout=90)


@pytest.mark.skipif(not BLENDER.is_file(), reason="Blender 5.3.1 unavailable")
def test_legacy_scene_without_detail_or_per_view_gaze(tmp_path):
    data = tmp_path / "scene-data"
    h, beta, views, rows = example()
    _, meta = _archive(data, h, beta, views, rows, "legacy", 96)
    # Recreate the original scene protocol without optional v2 fields.
    del meta["has_detail"], meta["likeness"]
    meta["gaze"] = "neutral"
    for view in meta["views"]:
        del view["gaze"]
    source = data / "scene.json"
    source.write_text(json.dumps(meta), encoding="utf8")
    deadline = monotonic() + 180
    _run(BLENDER, "build", data, tmp_path, "legacy", digest(source), deadline)
    blend = tmp_path / "head.blend"
    _run(BLENDER, "reopen", data, tmp_path, "legacy", digest(blend), deadline)
    proof = json.loads((tmp_path / "reopen.json").read_text(encoding="utf8"))
    assert proof["ok"] and not proof["detail_reset_roundtrip"]
    assert proof["shape_keys"] == 3 + len(h.dV) + len(h.dE)
    for entry in proof["sequence"]:
        np.testing.assert_allclose(entry["gaze"], FRONT, rtol=0., atol=4e-6)
    manual, adjust = extract(tmp_path, blend, BLENDER, timeout=90)
    assert not np.any(manual) and not np.any(adjust)


@pytest.mark.skipif(not BLENDER.is_file(), reason="Blender 5.3.1 unavailable")
def test_tone_and_moving_brows_are_separate_from_neutral(tmp_path):
    from portrait_fit import accents,appearance
    from test_detail import fixture
    h=layers()[0]
    rows,b,views=fixture(h,np.zeros_like(h.L),(1.,-8.))
    views[1]["expression"][3]=.35
    guide=appearance.brows(h,b,views,rows,profile=dict(shift=[.02]*5,width=[.11]*5,contrast=[.46]*5,views=2))
    tone=accents.mask(h,dict(upper=.5,lower=.12,lips=.16))
    folder=tmp_path/"scene-data"
    folder.mkdir()
    np.savez(folder/"brows.npz",**guide)
    stage_scene(tmp_path,h,b,views,rows,"tone-test",BLENDER,resolution=96,likeness=True,tone=tone)
    proof=json.loads((tmp_path/"reopen.json").read_text(encoding="utf8"))
    assert proof["tone_snapshots"]==2 and proof["posed_brows"]==2 and proof["brow_shading"]
    assert proof["neutral_brows_hidden"] and proof["neutral_restored"]
    with np.load(folder/"geometry.npz",allow_pickle=False) as z:
        np.testing.assert_allclose(z["tone"],tone)
        assert np.max(np.abs(z["brow_1"]-z["brow_0"]))>.1
        np.testing.assert_allclose(z["neutral"],h.V)


def test_invalid_tone_cannot_enter_scene(tmp_path):
    h,b,views,rows,*_=layers()
    with pytest.raises(ValueError,match="明暗"):
        _archive(tmp_path,h,b,views,rows,"invalid",96,tone=np.array([np.nan]))

