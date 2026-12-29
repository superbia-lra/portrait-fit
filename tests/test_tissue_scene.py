"""Synthetic, overlapping soft-tissue controls and independent photo actions."""
import json
import subprocess

import numpy as np
import pytest

from portrait_fit.manual import extract
from portrait_fit.scene import _archive, stage_scene
from portrait_fit.store import digest
from test_scene import BLENDER, example


def layers():
    head, beta, views, rows = example()
    detail = np.zeros_like(head.V)
    detail[1543, 0] = .003
    tissue = {k: np.zeros_like(head.V) for k in ("buccal", "malar")}
    tissue["malar"][1543, 2] = .013
    tissue["buccal"][1543, 2] = .007
    tissue["buccal"][3657, 0] = -.004
    views[0]["pose"] = dict(schema="view-1", topology=head.fingerprint,
                            indices=[474], offsets=[[0., .009, 0.]])
    views[0]["motion"] = dict(schema="motion-1", topology=head.fingerprint,
                              indices=[474, 1543], offsets=[[.003, 0., 0.], [0., .005, 0.]])
    views[1]["motion"] = dict(schema="motion-1", topology=head.fingerprint,
                              indices=[3657], offsets=[[0., -.004, 0.]])
    return head, beta, views, rows, detail, tissue


def test_tissue_archive_separates_landmarks_actions_neutral_and_manual(tmp_path):
    head, beta, views, rows, detail, tissue = layers()
    manual = np.zeros_like(head.V)
    manual[1543, 2] = -.004
    _, meta = _archive(tmp_path, head, beta, views, rows, "numeric", 96,
                       manual=manual, detail=detail, tissue=tissue)
    assert meta["tissue_regions"] == ["malar", "buccal"]
    assert meta["manual_mask"] == [1543]
    for original, archived in zip(views, meta["views"], strict=True):
        assert archived["used_ids"] == [168, 4, 2, 6]
        assert archived.get("pose") == original.get("pose")
        assert archived["motion"] == original["motion"]
    with np.load(tmp_path / "geometry.npz", allow_pickle=False) as geo:
        np.testing.assert_allclose(geo["neutral"], head.deform(beta) + detail + sum(tissue.values()))
        np.testing.assert_array_equal(geo["manual"], manual)
        np.testing.assert_array_equal(geo["detail"], detail)
        for region, field in tissue.items():
            np.testing.assert_array_equal(geo["tissue_" + region], field)


@pytest.mark.parametrize("bad", ["region", "width", "nonfinite", "text", "collapsed", "motion"])
def test_reject_bad_tissue_or_motion_before_writing(tmp_path, bad):
    head, beta, views, rows, detail, tissue = layers()
    if bad == "region":
        tissue["nose"] = tissue.pop("malar")
    elif bad == "width":
        tissue["malar"] = tissue["malar"][:, :2]
    elif bad == "nonfinite":
        tissue["malar"][0, 0] = np.nan
    elif bad == "text":
        tissue["malar"] = tissue["malar"].astype(str)
    elif bad == "collapsed":
        tissue = {"arch": -head.deform(beta)}
    else:
        views[0]["motion"]["topology"] = "other"
    with pytest.raises(ValueError, match="软组织"):
        _archive(tmp_path, head, beta, views, rows, "invalid", 96, tissue=tissue)
    assert not list(tmp_path.iterdir())


def test_empty_tissue_keeps_legacy_layout(tmp_path):
    head, beta, views, rows = example()
    _, meta = _archive(tmp_path, head, beta, views, rows, "legacy", 96, tissue={})
    assert "tissue_regions" not in meta
    with np.load(tmp_path / "geometry.npz", allow_pickle=False) as geo:
        assert not any(k.startswith("tissue_") for k in geo)
        np.testing.assert_array_equal(geo["neutral"], head.deform(beta))


def test_manual_volume_defaults_to_zero_without_a_fitted_region(tmp_path):
    head, beta, views, rows, _, fields = layers()
    _, meta = _archive(tmp_path, head, beta, views, rows, "brushes", 96, sculpt=fields)
    assert "tissue_regions" not in meta and meta["sculpt_regions"] == ["malar", "buccal"]
    with np.load(tmp_path / "geometry.npz", allow_pickle=False) as geo:
        np.testing.assert_array_equal(geo["neutral"], head.deform(beta))
        for name, field in fields.items():
            np.testing.assert_array_equal(geo["sculpt_" + name], field)


def test_captured_reduction_is_checked_on_its_original_surface(tmp_path, monkeypatch):
    head, beta, views, rows, detail, tissue = layers()
    base = head.deform(beta) + detail
    manual = -tissue["malar"]
    visited = []

    def surface_issues(self, vertices):
        visited.append(vertices.copy())
        return {"wrong_reference": np.array_equal(vertices, base + manual)}

    monkeypatch.setattr(type(head), "surface_issues", surface_issues)
    _archive(tmp_path, head, beta, views, rows, "reduction", 96,
             detail=detail, manual=manual, tissue=tissue)
    np.testing.assert_allclose(visited[-1], base + tissue["buccal"], atol=1.e-9, rtol=0.)


@pytest.mark.skipif(not BLENDER.is_file(), reason="Blender unavailable")
def test_tissue_roundtrip_with_local_edit_and_independent_motion(tmp_path):
    head, beta, views, rows, detail, tissue = layers()
    sculpt = {"malar": tissue["malar"] * .8, "chin_pad": tissue["buccal"] * .6}
    source, rebuilt = tmp_path / "auto", tmp_path / "manual"
    source.mkdir()
    rebuilt.mkdir()
    stage_scene(source, head, beta, views, rows, "auto", BLENDER, resolution=96,
                detail=detail, parts={"jaw": detail}, tissue=tissue, sculpt=sculpt)
    proof = json.loads((source / "reopen.json").read_text(encoding="utf8"))
    assert proof["tissue_reset_roundtrip"] and proof["tissue_controls"] == ["malar", "buccal"]
    assert proof["volume_reset_roundtrip"] and proof["volume_controls"] == ["malar", "chin_pad"]
    assert proof["motion_snapshots"] == 2 and proof["max_projection_error_px"] <= .25
    assert [s.get("view_motion", False) for s in proof["sequence"]] == [True, True, True, False]
    assert [s.get("view_action", False) for s in proof["sequence"]] == [True, False, True, False]
    original = source / "head.blend"
    before = digest(original)
    copy = tmp_path / "working copy.blend"
    invalid = tmp_path / "invalid range.blend"
    script = """
import bpy, sys
src, dest, invalid = sys.argv[sys.argv.index("--")+1:]
bpy.ops.wm.open_mainfile(filepath=src, load_ui=False, use_scripts=False)
main = bpy.context.scene
head = main.objects[main["head"]]
keys = head.data.shape_keys.key_blocks
assert not any(k.name.startswith(("Pose · ", "Motion · ")) for k in keys)
snap = next(s for s in bpy.data.scenes if s.get("index") == 2)
bpy.context.window.scene = snap
obj = snap.objects[snap["head"]]
actions = obj.data.shape_keys.key_blocks
def point():
    obj.data.shape_keys.update_tag()
    bpy.context.view_layer.update()
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices[474].co.copy()
both = point()
actions["Motion · 本张软组织动作"].value = 0.
pose = point()
actions["Pose · 本张表情细节"].value = 0.
base = point()
assert abs((both - pose).x - .003) < 4e-6
assert abs((pose - base).z - .009) < 4e-6
actions["Pose · 本张表情细节"].value = actions["Motion · 本张软组织动作"].value = 1.
bpy.context.window.scene = main
keys["Tissue · malar"].value = 0.
keys["Tissue · buccal"].value = .5
keys["Volume · malar"].value = -.75
keys["Volume · chin_pad"].value = .5
keys["Local · 减弱下颌"].value = 1.
keys["Edit · 手动修形"].data[1543].co.z += .006
bpy.ops.wm.save_as_mainfile(filepath=dest, compress=True)
keys["Volume · malar"].slider_min = -2.
keys["Volume · malar"].value = -1.5
bpy.ops.wm.save_as_mainfile(filepath=invalid, compress=True)
"""
    subprocess.run([str(BLENDER), "--background", "--factory-startup", "--disable-autoexec",
                    "--python-exit-code", "1", "--python-expr", script, "--",
                    str(original), str(copy), str(invalid)],
                   capture_output=True, check=True, timeout=100)
    saved = digest(copy)
    with pytest.raises(ValueError, match="Volume amount"):
        extract(source, invalid, BLENDER, timeout=90)
    manual, adjust = extract(source, copy, BLENDER, timeout=90)
    expected = -detail - tissue["malar"] - .5 * tissue["buccal"]
    expected += -.75 * sculpt["malar"] + .5 * sculpt["chin_pad"]
    expected[1543, 1] += .006
    np.testing.assert_allclose(manual, expected, rtol=0., atol=2.e-6)
    assert not adjust.any()
    stage_scene(rebuilt, head, beta, views, rows, "captured", BLENDER, resolution=96,
                manual=manual, detail=detail, tissue=tissue, sculpt=sculpt)
    proof = json.loads((rebuilt / "reopen.json").read_text(encoding="utf8"))
    assert not proof["tissue_controls"] and not proof["local_controls"] and not proof["volume_controls"]
    assert proof["motion_snapshots"] == 2 and proof["max_projection_error_px"] <= .25
    with np.load(rebuilt / "scene-data" / "geometry.npz", allow_pickle=False) as geo:
        np.testing.assert_allclose(geo["neutral"] + geo["manual"],
                                   head.deform(beta) + detail + sum(tissue.values()) + expected,
                                   rtol=0., atol=2.e-6)
    repeated, _ = extract(rebuilt, rebuilt / "head.blend", BLENDER, timeout=90)
    np.testing.assert_array_equal(repeated, manual)
    with pytest.raises(ValueError):
        extract(rebuilt, copy, BLENDER, timeout=90)
    assert digest(original) == before and digest(copy) == saved
