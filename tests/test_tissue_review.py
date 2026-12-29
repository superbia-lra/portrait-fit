"""Photo-free checks of the direct 0.2 / 0.3 review and its image composition."""
from dataclasses import replace
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from portrait_fit import tissue_review as review
from portrait_fit.camera import project
from portrait_fit.review import _frame, _reference
from test_review import H, demo


def read_page(folder):
    html = (folder / "tissue.html").read_text(encoding="utf8")
    match = re.search('id="dataset">(.*?)</script>', html, re.S)
    assert match and html == review.SKIN.read_text(encoding="utf8").replace("__TISSUE_DATA__", match[1])
    return json.loads(match[1]), html


def case(tmp_path, *, applied=True, motion=True, reference=True):
    v, row = demo(tmp_path)
    v["index"] = 6
    v["expression"][0] = .12
    v["pose"] = dict(schema="view-1", topology=H.fingerprint, indices=[10], offsets=[[0., .02, 0.]])
    if motion:
        v["motion"] = dict(schema="motion-1", topology=H.fingerprint, indices=[11], offsets=[[.03, 0., 0.]])
    v["gaze"] = [[0., 0., 1.], [0., 0., 1.]]
    # An existing edit in 0.2 must not disappear from the baseline.
    before = replace(H, V=H.V.copy())
    before.V[15, 0] += .05
    after = replace(before, V=before.V.copy())
    if applied:
        after.V[16, 1] += .04
    folder = tmp_path / "review"
    card = dict(photo=[-4., -2., 102., 145.], mirror=True,
                ref=_reference(folder, row) if reference else None,
                markers=["PRIVATE"], mesh="wrong-baseline.png")
    beta = np.zeros(len(H.dV))
    tissue = dict(applied=applied, internal="PRIVATE", regions={
        "malar":dict(reason="accepted" if applied else "weak_support",
                     views=np.int64(3), groups=2, peak_mm=.4 if applied else 0., debug="PRIVATE"),
        "orbital":dict(reason="inconsistent", views=2, groups=2, peak_mm=0.),
    })
    return dict(folder=folder, title="工程 </script><img> & 版本", tissue=tissue, cards=[card],
                frames=[(v, _frame(after, beta, v))], before=before, after=after,
                beta=beta, guide=None, size=96, credit="<script>署名</script>")


def test_direct_baseline_camera_zero_expression_and_isolated_motion(tmp_path, monkeypatch):
    inputs = case(tmp_path)
    view, crop = inputs["frames"][0]
    frozen = json.dumps(view)
    old, new = inputs["before"].V.copy(), inputs["after"].V.copy()
    calls, brows = [], object()
    inputs["guide"] = object()

    def follow(head, beta, v, guide):
        assert head is inputs["before"] and v is view and guide is inputs["guide"]
        return brows

    def render(head, beta, v, box, size, **options):
        assert box is crop and beta is inputs["beta"] and size == 96
        assert all(v[k] is view[k] for k in ("K", "R", "t"))
        assert not set(v).intersection(("pose", "motion"))
        calls.append((head.V.copy(), v, options))
        return b"png" + bytes([len(calls)])

    monkeypatch.setattr(review.accents, "follow", follow)
    monkeypatch.setattr(review, "render", render)
    result = review.write(**inputs)
    assert json.loads(json.dumps(result)) == result
    assert result["applied"] and result["views"] == result["motion_views"] == result["reference_views"] == 1
    assert len(calls) == 5
    pose = np.zeros_like(old)
    pose[10, 1] = .02
    motion = np.zeros_like(old)
    motion[11, 0] = .03
    for (v, _, _), expected in zip(calls, (old, new, old+pose, new+pose, new+pose+motion), strict=True):
        np.testing.assert_array_equal(v, expected)
    for _, v, options in calls[:2]:
        assert not options and not np.any(v["expression"])
    for _, v, options in calls[2:]:
        assert v["expression"] is view["expression"]
        assert options["brows"] is brows and options["gaze"] is view["gaze"] and "tone" not in options
    assert json.dumps(view) == frozen
    np.testing.assert_array_equal(old, inputs["before"].V)
    np.testing.assert_array_equal(new, inputs["after"].V)
    data, html = read_page(inputs["folder"])
    assert data["title"] == inputs["title"] and data["credit"] == inputs["credit"]
    assert "PRIVATE" not in html and "wrong-baseline" not in html and "offsets" not in html
    assert "</script><img>" not in html and "<script>署名" not in html
    assert "0.40 毫米" in html and "多张照片的方向不一致" in html
    assert str(tmp_path) not in html and "proof%2001.png" in html
    c, = data["cards"]
    assert c["id"] == "P07" and c["motion"] and c["mirror"]
    assert c["photo"] == inputs["cards"][0]["photo"]
    for n, name in enumerate([*c["neutral"], c["snapshot"][0], c["fixed"], c["snapshot"][1]]):
        assert (inputs["folder"]/name).read_bytes() == b"png"+bytes([n+1])


def test_common_projected_focus_depth_and_whitelisted_signals(tmp_path, monkeypatch):
    inputs = case(tmp_path)
    view, crop = inputs["frames"][0]
    view["motion"]["signals"] = dict(transition={"kind":"PRIVATE"}, mouth={}, cheeks={}, lower_lids={}, extra="PRIVATE")
    regions = inputs["tissue"]["regions"]
    regions["malar"]["depth"] = np.bool_(True)
    regions["arch"] = dict(reason="accepted", views=3, groups=2, peak_mm=.11, depth=False)
    monkeypatch.setattr(review, "render", lambda *a, **kw: b"png")
    result = review.write(**inputs)
    assert result["regions"]["malar"]["depth"] is True
    assert result["regions"]["arch"]["depth"] is False
    assert "depth" not in result["regions"]["orbital"]
    data, html = read_page(inputs["folder"])
    assert "PRIVATE" not in html
    assert "仅平面调整" in html and "独立斜拍支持" in html and "毫米表示模型" in html
    card, = data["cards"]
    assert card["signals"] == ["mouth", "cheeks", "lower_lids", "transition"]
    head = inputs["before"]
    vertices = head.deform(inputs["beta"], view["expression"])
    vertices[10, 1] += .02
    xy = project(head.anchors(vertices), view["K"], view["R"], view["t"])
    uv = (xy + .5 - np.asarray(crop[:2])) / crop[2]
    assert set(card["focus"]) == set(review.FOCUS)
    for key, ids in review.FOCUS.items():
        x, y, w, h = card["focus"][key]
        assert 0 < w == h < 1 and min(x, y) >= 0 and max(x+w, y+h) <= 1.000001
        pts = uv[np.isin(head.ids, ids)]
        assert np.all(pts >= [x, y]) and np.all(pts <= [x+w, y+h])


@pytest.mark.parametrize(("applied", "motion", "count"), [(False, False, 2), (True, False, 4), (False, True, 3)])
def test_partial_support_reuses_identical_frames_without_new_actions(tmp_path, monkeypatch, applied, motion, count):
    inputs = case(tmp_path, applied=applied, motion=motion, reference=False)
    monkeypatch.setattr(review, "render", lambda *a, **kw: b"png")
    result = review.write(**inputs)
    assert result["reference_views"] == 0 and result["motion_views"] == int(motion)
    cards = read_page(inputs["folder"])[0]["cards"]
    c, = cards
    assert c["ref"] is None and c["motion"] == motion
    assert (c["neutral"][0] != c["neutral"][1]) == applied
    assert (c["snapshot"][0] != c["fixed"]) == applied
    assert (c["snapshot"][1] != c["fixed"]) == motion
    assert len(list(inputs["folder"].glob("*.png"))) == count


def test_invalid_motion_not_silently_omitted_and_no_frames(tmp_path):
    inputs = case(tmp_path)
    inputs["frames"][0][0]["motion"]["topology"] = "wrong"
    with pytest.raises(ValueError):
        review.write(**inputs)
    assert not (inputs["folder"] / "tissue.html").exists()
    with pytest.raises(ValueError):
        review.write(**dict(inputs, frames=[]))
    result = review.write(**dict(inputs, frames=[], cards=[]))
    assert result["views"] == 0 and read_page(inputs["folder"])[0]["cards"] == []


def test_synthetic_png_and_optional_node_round_trip(tmp_path):
    inputs = case(tmp_path)
    review.write(**inputs)
    folder = inputs["folder"]
    images = list(folder.glob("*.png"))
    assert len(images) == 5
    for f in images:
        with Image.open(f) as im:
            assert im.size == (96, 96) and im.mode == "RGBA"
            im.verify()
    node = shutil.which("node")
    if node:
        subprocess.run([node, str(Path(__file__).with_name("tissue_ui.cjs")), str(folder/"tissue.html")],
                       check=True, timeout=30)
