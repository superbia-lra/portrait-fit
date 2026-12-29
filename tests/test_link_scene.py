"""Photo-local shape keys must leave the parent snapshot and neutral editable."""
from copy import deepcopy
import json
import subprocess
from time import monotonic

import numpy as np
import pytest

from portrait_fit import scene
from portrait_fit.manual import extract
from portrait_fit.store import digest
from test_scene import BLENDER
from test_tissue_scene import layers


def linked():
    h, beta, views, rows, detail, tissue = layers()
    # Deliberately reversed order, shared vertices and non-contiguous view IDs.
    parts = {
        "mouth": dict(indices=[474], offsets=[[.005, -.001, 0.]]),
        "cheek": dict(indices=[1543, 3657], offsets=[[0., .003, .002], [.001, .003, 0.]]),
        "fold": dict(indices=[474, 1543], offsets=[[-.002, 0., .003], [0., -.001, 0.]]),
        "eyes": dict(indices=[3657], offsets=[[0., -.002, .001]]),
    }
    views[0]["linkage"] = dict(schema="linkage-1", topology=h.fingerprint, parts=parts)
    manual = np.zeros_like(h.V)
    manual[1543, 1] = -.002
    return h, beta, views, rows, dict(detail=detail, tissue=tissue, manual=manual)


def test_archive_projects_each_part_once_and_keeps_old_state(tmp_path, monkeypatch):
    h, beta, views, rows, options = linked()
    original = deepcopy(views)
    baseline = deepcopy(views)
    del baseline[0]["linkage"]
    projected = []
    project = scene.project

    def capture(vertices, *args):
        projected.append(vertices.copy())
        return project(vertices, *args)

    monkeypatch.setattr(scene, "project", capture)
    _, previous = scene._archive(tmp_path / "old", h, beta, baseline, rows, "old", 96, **options)
    _, meta = scene._archive(tmp_path / "new", h, beta, views, rows, "new", 96, **options)
    assert [v["index"] for v in meta["views"]] == [2, 0]
    for old, new in zip(previous["views"], meta["views"], strict=True):
        assert old == {k: v for k, v in new.items() if k != "linkage"}
    assert "linkage" not in meta["views"][1]
    archived = meta["views"][0]["linkage"]
    assert archived == original[0]["linkage"] == views[0]["linkage"]
    assert list(archived["parts"]) == ["eyes", "fold", "cheek", "mouth"]
    expected = projected[0].copy()
    for field in original[0]["linkage"]["parts"].values():
        expected[field["indices"]] += field["offsets"]
    np.testing.assert_allclose(projected[2], expected, rtol=0., atol=1.e-12)
    np.testing.assert_array_equal(projected[3], projected[1])
    with (np.load(tmp_path / "old/geometry.npz", allow_pickle=False) as old,
          np.load(tmp_path / "new/geometry.npz", allow_pickle=False) as new):
        assert old.files == new.files
        for key in old.files:
            np.testing.assert_array_equal(old[key], new[key])


@pytest.mark.parametrize("failure", ["topology", "region", "repeated", "nonfinite", "missing"])
def test_invalid_linkage_rejected_before_writing(tmp_path, failure):
    h, beta, views, rows, options = linked()
    layer = views[0]["linkage"]
    if failure == "topology":
        layer["topology"] = "foreign"
    elif failure == "region":
        layer["parts"]["other"] = layer["parts"].pop("mouth")
    elif failure == "repeated":
        layer["parts"]["fold"]["indices"] = [474, 474]
    elif failure == "nonfinite":
        layer["parts"]["fold"]["offsets"][0][1] = np.nan
    else:
        layer["parts"]["fold"]["offsets"].pop()
    with pytest.raises(ValueError):
        scene._archive(tmp_path, h, beta, views, rows, "bad", 96, **options)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not BLENDER.is_file(), reason="Blender unavailable")
def test_blender_checks_portable_indices_before_creating_keys(tmp_path):
    h, beta, views, rows, options = linked()
    fields = views[0].pop("linkage")
    data = tmp_path / "scene-data"
    _, meta = scene._archive(data, h, beta, views, rows, "invalid", 96, **options)
    fields["parts"]["eyes"]["indices"] = [-1]
    meta["views"][0]["linkage"] = fields
    path = data / "scene.json"
    path.write_text(json.dumps(meta), encoding="utf8")
    with pytest.raises(RuntimeError, match="分区表情"):
        scene._run(BLENDER, "build", data, tmp_path, "invalid", digest(path), monotonic() + 90)
    assert not (tmp_path / "head.blend").exists()


@pytest.mark.skipif(not BLENDER.is_file(), reason="Blender unavailable")
def test_blender_linkage_reset_is_local_and_cannot_enter_edit(tmp_path):
    h, beta, views, rows, options = linked()
    views[1]["linkage"] = dict(schema="linkage-1", topology=h.fingerprint, parts={
        "cheek": dict(indices=[1543], offsets=[[.002, .001, 0.]])})
    scene.stage_scene(tmp_path, h, beta, views, rows, "linked", BLENDER, resolution=96, **options)
    proof = json.loads((tmp_path / "reopen.json").read_text(encoding="utf8"))
    assert proof["linkage_snapshots"] == 2 and proof["linkage_reset_roundtrip"]
    assert proof["linkage_controls"] == ["eyes", "fold", "cheek", "mouth"]
    assert proof["max_projection_error_px"] <= .25
    sequence = proof["sequence"]
    assert [s["index"] for s in sequence] == [2, 0, 2, None]
    assert [s["linkage_combinations"] for s in sequence[:-1]] == [16, 2, 16]
    assert sequence[1]["linkage_controls"] == ["cheek"]
    assert sequence[0] == sequence[2] and proof["neutral_restored"]
    meta = json.loads((tmp_path / "scene-data/scene.json").read_text(encoding="utf8"))
    incomplete = deepcopy(proof)
    incomplete["sequence"][1]["linkage_combinations"] = 0
    with pytest.raises(ValueError, match="联动"):
        scene._check_linkage_proof(meta, incomplete)

    original = tmp_path / "head.blend"
    before = digest(original)
    copy = tmp_path / "working.blend"
    script = """
import bpy, sys
src, dst = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.open_mainfile(filepath=src, load_ui=False, use_scripts=False)
main = bpy.context.scene
def keys(s):
    return s.objects[s["head"]].data.shape_keys.key_blocks
assert not any(name.startswith("Link.") for name in keys(main).keys())
snapshots = {s["index"]: s for s in bpy.data.scenes if s != main}
snap = snapshots[2]
bpy.context.window.scene = snap
obj = snap.objects[snap["head"]]
actions = keys(snap)
def vertex():
    obj.data.shape_keys.update_tag()
    bpy.context.view_layer.update()
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices[474].co.copy()
full = vertex()
actions["Link.mouth · 口周"].value = .5
half = vertex()
assert abs((full - half).x - .0025) < 4.e-6
for key in actions:
    if key.name.startswith("Link."):
        key.value = 0.
old = vertex()
assert abs((full - old).x - .003) < 4.e-6
assert abs((full - old).y + .003) < 4.e-6
assert abs((full - old).z + .001) < 4.e-6
assert actions["Motion · 本张软组织动作"].value == actions["Pose · 本张表情细节"].value == 1.
assert keys(snapshots[0])["Link.cheek · 面颊"].value == 1.
bpy.context.window.scene = main
bpy.ops.wm.save_as_mainfile(filepath=dst, compress=True)
"""
    subprocess.run([str(BLENDER), "--background", "--factory-startup", "--disable-autoexec",
                    "--python-exit-code", "1", "--python-expr", script, "--", str(original), str(copy)],
                   capture_output=True, check=True, timeout=100)
    manual, adjust = extract(tmp_path, copy, BLENDER, timeout=90)
    np.testing.assert_array_equal(manual, options["manual"])
    assert not adjust.any() and digest(original) == before

    # A separately reconstructed project needs only the numerical archive.
    rebuilt = tmp_path / "rebuilt"
    rebuilt.mkdir()
    data = tmp_path / "scene-data"
    deadline = monotonic() + 150
    scene._run(BLENDER, "build", data, rebuilt, "linked", digest(data / "scene.json"), deadline)
    scene._run(BLENDER, "reopen", data, rebuilt, "linked", digest(rebuilt / "head.blend"), deadline)
    replay = json.loads((rebuilt / "reopen.json").read_text(encoding="utf8"))
    assert replay["sequence"] == sequence
