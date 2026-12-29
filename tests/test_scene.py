"""Synthetic cameras only. The scene stage must never read an observation's image."""
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copytree, which
from time import monotonic

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation

from portrait_fit.head import load_head
from portrait_fit.scene import _run, stage_scene
from portrait_fit.store import digest


BLENDER = Path(os.environ.get("BLENDER_EXE") or which("blender") or "")


def example():
    h = load_head()
    beta = np.linspace(-.35, .5, len(h.dV)).tolist()
    # Deliberately noncontiguous and out of order. Only row indices 2 and 0 are valid.
    rows = [dict(width=683, height=1025, weights=[1, 0] * 234 + [0] * 10),
            None, dict(width=1311, height=800, weights=[1] * 468 + [0] * 10)]
    for j in (0, 2):
        rows[j].update(path="DO-NOT-OPEN.jpg", raw_xy=object(), option=object())
    views = []
    for i, x, y, angle, expr in [
        (2, 1190, 1140, 18, [.18, .7, .12, .09, -.1]),
        (0, 1220, 1240, -35, [0, 0, 0, .14, .12]),
    ]:
        K = [[x, 0, .48 * rows[i]["width"]], [0, y, .55 * rows[i]["height"]], [0, 0, 1]]
        R = Rotation.from_euler("xyz", [5, angle, 2], degrees=True).as_matrix() @ np.diag([1, -1, -1])
        views.append(dict(index=i, K=K, R=R.tolist(), t=[1., -.6, 52.],
                          expression=expr, used_ids=[168, 4, 2, 6], unused=object()))
    return h, beta, views, rows


@pytest.mark.parametrize("old", ["head.blend", "reopen.json", "scene-data/geometry.npz",
                                 "scene-data/scene.json", "review/neutral/front.png"])
def test_preserves_previous_files(tmp_path, old):
    target = tmp_path / old
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"pre-existing edits")
    with pytest.raises(FileExistsError):
        stage_scene(tmp_path, *example(), "runA", BLENDER, resolution=128)
    assert target.read_bytes() == b"pre-existing edits"
    assert [f for f in tmp_path.rglob("*") if f.is_file()] == [target]


def test_stale_run_cannot_stage_a_scene(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"run_id": "previous"}), encoding="utf-8")
    with pytest.raises(ValueError, match="运行编号"):
        stage_scene(tmp_path, *example(), "runA", BLENDER, resolution=128)
    assert not (tmp_path / "scene-data").exists()


def test_missing_blender_keeps_portable_data_without_claiming_reopen(tmp_path):
    with pytest.raises(FileNotFoundError, match="Blender"):
        stage_scene(tmp_path, *example(), "offline", None)
    assert {f.relative_to(tmp_path).as_posix() for f in tmp_path.rglob("*") if f.is_file()} == {
        "scene-data/scene.json", "scene-data/geometry.npz"}


@pytest.mark.parametrize(("name", "change"), [
    ("geometry.npz", "replace"), ("geometry.npz", "remove"),
    ("brows.npz", "replace"), ("brows.npz", "remove"), ("brows.npz", "add"),
])
def test_input_changes_at_end_of_reopen_block_publication(tmp_path, monkeypatch, name, change):
    if name == "brows.npz" and change != "add":
        (tmp_path / "scene-data").mkdir()
        np.savez(tmp_path / "scene-data/brows.npz", V=np.eye(3), F=[[0, 1, 2]])

    def simulated_run(blender, step, data, work, run_id, fingerprint, deadline):
        if step == "build":
            (work / "head.blend").write_bytes(b"synthetic build")
            return
        assert step == "reopen"
        frames = work / "review" / "neutral"
        frames.mkdir(parents=True)
        manifest = data / "scene.json"
        proof = dict(ok=True, run_id=run_id, scene_sha256=digest(manifest),
                     blend_sha256=fingerprint, renders={})
        for _, stem, _ in json.loads(manifest.read_text(encoding="utf-8"))["angles"]:
            frame = frames / f"{stem}.png"
            frame.write_bytes(stem.encode("ascii"))
            proof["renders"][stem] = digest(frame)
        (work / "reopen.json").write_text(json.dumps(proof), encoding="utf-8")
        target = data / name
        if change == "remove":
            target.rename(target.with_suffix(".old"))
        else:
            target.write_bytes(b"changed after rendering")

    monkeypatch.setattr("portrait_fit.scene._run", simulated_run)
    with pytest.raises(ValueError, match="建场输入"):
        stage_scene(tmp_path, *example(), "changed", Path(__file__))
    assert not (tmp_path / "head.blend").exists()
    assert not (tmp_path / "review").exists()
    assert not (tmp_path / "reopen.json").exists()


@pytest.mark.parametrize("case", [
    "missing", "short", "long", "disabled", "one_disabled", "no_ids", "empty_ids",
    "repeated", "unknown", "negative", "float_ids", "non_finite",
])
def test_rejects_inconsistent_landmark_mask_before_archiving(tmp_path, case):
    h, beta, views, rows = example()
    view = views[1]
    row = rows[view["index"]]
    if case == "missing":
        del row["weights"]
    elif case == "short":
        row["weights"].pop()
    elif case == "long":
        row["weights"].append(0)
    elif case == "disabled":
        row["weights"] = [0] * 478
    elif case == "one_disabled":
        row["weights"][view["used_ids"][0]] = 0
    elif case == "no_ids":
        del view["used_ids"]
    elif case == "empty_ids":
        view["used_ids"] = []
    elif case == "repeated":
        view["used_ids"].append(view["used_ids"][0])
    elif case == "unknown":
        view["used_ids"].append(478)
    elif case == "negative":
        view["used_ids"].append(-1)
    elif case == "float_ids":
        view["used_ids"][0] = 168.
    elif case == "non_finite":
        row["weights"][33] = np.nan
    with pytest.raises(ValueError, match="遮罩"):
        stage_scene(tmp_path, h, beta, views, rows, "invalid-mask", None)
    assert not (tmp_path / "scene-data").exists()


@pytest.mark.parametrize("bad", ["index", "duplicate", "expression", "infinite", "brows"])
def test_rejects_invalid_state_before_launch(tmp_path, bad):
    h, beta, views, rows = example()
    if bad == "index":
        views[0]["index"] = -1
    if bad == "duplicate":
        views.append(views[0])
    if bad == "expression":
        views[0]["expression"].pop()
    if bad == "infinite":
        views[0]["K"][1][1] = float("inf")
    if bad == "brows":
        (tmp_path / "scene-data").mkdir()
        np.savez(tmp_path / "scene-data/brows.npz", V=np.eye(3), F=[[1, 2, 3]])
    with pytest.raises(ValueError):
        stage_scene(tmp_path, h, beta, views, rows, "runB", BLENDER, resolution=128)
    assert not (tmp_path / "head.blend").exists()
    assert not (tmp_path / "reopen.json").exists()


@pytest.mark.skipif(not BLENDER.is_file(), reason="Blender 5.3.1 unavailable")
def test_reopen_all_states_and_neutral_renders(tmp_path):
    tmp_path = tmp_path / "中文目录 # {test}"
    tmp_path.mkdir()
    h, beta, views, rows = example()
    assets = tmp_path / "scene-data"
    assets.mkdir()
    np.savez(assets / "brows.npz", V=[[0, 1, 11], [2, 2, 11], [1, 2, 11]], F=[[0, 1, 2]])
    cards = stage_scene(tmp_path, h, beta, views, rows, "runC", BLENDER, resolution=160)
    saved = (tmp_path / "head.blend").read_bytes()
    assert b"DO-NOT-OPEN" not in saved
    proof = json.loads((tmp_path / "reopen.json").read_text(encoding="utf-8"))
    assert proof["ok"] is True and proof["run_id"] == "runC"
    assert proof["blender"].startswith("5.3.")
    assert proof["blend_sha256"] == sha256(saved).hexdigest()
    assert proof["brows"] and proof["neutral_brows_hidden"]
    assert proof["max_projection_error_px"] <= .25
    assert proof["neutral_restored"]
    assert proof["editable_front_view"]
    assert proof["manual_reset_roundtrip"]
    assert proof["vertices"] == len(h.V)
    assert proof["shape_keys"] >= 3 + len(h.dV) + len(h.dE)
    checked = proof["sequence"]
    assert [q["index"] for q in checked] == [2, 0, 2, None]
    assert checked[0] == checked[2]
    assert checked[0]["width"] == 1311 and checked[1]["height"] == 1025
    assert checked[0]["mask_sha256"] != checked[1]["mask_sha256"]
    assert checked[0]["expression_sha256"] != checked[1]["expression_sha256"]
    assert checked[-1]["width"] == checked[-1]["height"] == 160
    assert checked[-1]["pixel_aspect"] == [1, 1]
    text = (assets / "scene.json").read_text(encoding="utf-8")
    assert "DO-NOT-OPEN" not in text
    meta = json.loads(text)
    assert meta["fingerprint"] == h.fingerprint
    assert [item["index"] for item in meta["views"]] == [2, 0]
    with np.load(assets / "geometry.npz", allow_pickle=False) as data:
        assert all(data[name].dtype.kind in "iufb" for name in data)
        np.testing.assert_allclose(data["neutral"], h.deform(beta))
        np.testing.assert_array_equal(data["F"], h.F)
        np.testing.assert_allclose(data["eye_centers"], h.eye_centers(beta))
        np.testing.assert_array_equal(data["ids"], h.ids)
        np.testing.assert_array_equal(data["tri"], h.tri)
    assert len(cards) == len({c["label"] for c in cards}) == 5
    assert cards[2]["path"] == "neutral/front.png"
    hashes = set()
    for card in cards:
        png = tmp_path / "review" / card["path"]
        with Image.open(png) as image:
            assert image.size == (160, 160)
            assert np.asarray(image.convert("L")).std() > 12
        hashes.add(sha256(png.read_bytes()).hexdigest())
    assert len(hashes) == 5
    assert hashes == set(proof["renders"].values())

    # Rebuild in a second directory with only numeric arrays and the manifest.
    # Never reopen the initial .blend or read observation files during this pass.
    rebuilt = tmp_path / "重新建场"
    source = copytree(assets, rebuilt / "scene-data")
    deadline = monotonic() + 120
    _run(BLENDER, "build", source, rebuilt, "runC", digest(source / "scene.json"), deadline)
    _run(BLENDER, "reopen", source, rebuilt, "runC", digest(rebuilt / "head.blend"), deadline)
    checked = json.loads((rebuilt / "reopen.json").read_text(encoding="utf-8"))
    assert checked["ok"] and checked["brows"]
    for key in ("scene_sha256", "sequence", "vertices", "shape_keys", "manual_reset_roundtrip"):
        assert checked[key] == proof[key]
