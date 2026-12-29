"""Synthetic upgrade fixtures. An absent 0.2 guide is a frozen decision too."""
from dataclasses import replace
import json

import numpy as np
import pytest

from portrait_fit import appearance, scene, store
from portrait_fit.head import load_head
from test_detail import fixture


def test_stage_preserves_explicitly_absent_guide(tmp_path, monkeypatch):
    h = load_head()
    rows, beta, views = fixture(h, np.zeros_like(h.L), (0, -8))

    def unexpected(*args, **kwargs):
        pytest.fail("An absent guide must not be inferred from the original measurements")

    monkeypatch.setattr(appearance, "brows", unexpected)
    monkeypatch.setattr(appearance, "old_brows", unexpected)
    # Stop after staging the numeric archive, before Blender is needed.
    with pytest.raises(FileNotFoundError, match="Blender"):
        scene.stage_scene(tmp_path, h, beta, views, rows, "no-guide", None,
                          likeness=True, fixed_brows=True)
    data = tmp_path / "scene-data"
    meta = json.loads((data / "scene.json").read_text(encoding="utf8"))
    assert meta["brows_sha256"] is None and not (data / "brows.npz").exists()
    with np.load(data / "geometry.npz", allow_pickle=False) as geo:
        assert "arch_shade" not in geo and not any(k.startswith("brow_") for k in geo)


def test_frozen_snapshots_follow_only_original_detail(tmp_path):
    h = load_head()
    rows, beta, views = fixture(h, np.zeros_like(h.L), (0, -8))
    views[1]["expression"][3] = .35
    # Lateral shifts deliberately move the material coordinates of raised brows.
    detail = np.zeros_like(h.V)
    detail[:, 0] = .012
    field = detail * 2
    profile = dict(shift=[.02]*5, width=[.11]*5, contrast=[.46]*5, views=2)
    guide = appearance.brows(replace(h, V=h.V + detail), beta, views, rows, profile=profile)
    assert guide is not None

    def archive(name, **options):
        path = tmp_path / name
        path.mkdir()
        np.savez_compressed(path / "brows.npz", **guide)
        before = store.digest(path / "brows.npz")
        _, meta = scene._archive(path, h, beta, views, rows, name, 96,
                                 detail=detail, likeness=True, **options)
        assert meta["brows_sha256"] == before
        with np.load(path / "geometry.npz", allow_pickle=False) as geo:
            return {key: geo[key] for key in ("neutral", "brow_0", "brow_1", "arch_shade")}

    original = archive("parent")
    upgraded = archive("upgraded", tissue={"malar": field}, fixed_brows=True)
    manual = archive("sculpt", tissue={"malar": field}, manual=-.5 * field)
    same_surface = archive("sculpt-reference", manual=.5 * field)
    np.testing.assert_allclose(upgraded["neutral"], original["neutral"] + field)
    for key in ("brow_0", "brow_1", "arch_shade"):
        np.testing.assert_array_equal(upgraded[key], original[key])
        np.testing.assert_allclose(manual[key], same_surface[key], atol=1.e-12, rtol=0.)
    assert not np.array_equal(original["brow_1"], original["brow_0"])
    assert not np.array_equal(manual["brow_1"], original["brow_1"])


def test_upgrade_freezes_absence_but_capture_tracks_the_completed_edit(tmp_path, monkeypatch):
    from portrait_fit import likeness, manual, review, soft, tissue_review, workflow
    from test_session import fake_scene
    from test_tissue_workflow import begin

    for module in (likeness, review, tissue_review):
        monkeypatch.setattr(module, "render", lambda *a, **kw: b"synthetic")
    monkeypatch.setattr(workflow, "brows", lambda *a, **kw: None)
    root, parent = begin(tmp_path, monkeypatch)
    assert not (parent / "scene-data/brows.npz").exists()

    def unexpected(*args, **kwargs):
        pytest.fail("Upgrade must reuse the parent guide decision")

    monkeypatch.setattr(workflow, "brows", unexpected)
    monkeypatch.setattr(appearance, "brows", unexpected)
    with pytest.raises(FileNotFoundError, match="Blender"):
        workflow.tissue(root, None, version=parent.name)
    interrupted = parent.parent / "v002"
    assert store.load(interrupted / "scene-data/scene.json")["brows_sha256"] is None
    auto = workflow.resume(root, interrupted.name, None, scene_fn=fake_scene)
    sol = store.load(auto / "solution.json")
    h = load_head()
    edit = -.5 * soft.offset(h, sol)
    assert np.any(edit)
    copy = tmp_path / "edit.blend"
    copy.write_bytes(b"synthetic")
    monkeypatch.setattr(manual, "extract", lambda *a, **kw: (edit, np.zeros(len(h.dV))))
    observed = []

    def capture_guide(model, *args, **kwargs):
        observed.append(model.V)

    monkeypatch.setattr(workflow, "brows", capture_guide)
    captured = manual.capture(root, copy, None, version=auto.name, scene_fn=fake_scene)
    saved = store.load(captured / "solution.json")
    assert len(observed) == 1
    np.testing.assert_array_equal(observed[0], manual.overlay(h, saved).V)
