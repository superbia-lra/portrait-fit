import hashlib
import json
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import portrait_fit.observe as module
from portrait_fit.observe import observe, read_image


def picture(path, orientation=1, flip=False):
    data = np.arange(24 * 36 * 3, dtype=np.uint8).reshape(24, 36, 3)
    exif = Image.Exif()
    exif[274] = orientation
    Image.fromarray(data[:, ::-1] if flip else data).save(path, exif=exif)
    return data


def face():
    return [SimpleNamespace(x=0.25, y=0.75) for _ in range(478)]


@pytest.fixture
def detector(tmp_path, monkeypatch):
    model = tmp_path / "测试模型.task"
    model.write_bytes(b"test")
    monkeypatch.setattr(module, "MODEL_SHA256", hashlib.sha256(b"test").hexdigest())
    state = SimpleNamespace(model=model, inputs=[], results=[])

    def detect(data):
        state.inputs.append(data)
        return state.results.pop(0) if state.results else [face()]

    @contextmanager
    def fake_detector(buffer):
        assert buffer == b"test"
        yield detect

    monkeypatch.setattr(module, "_detector", fake_detector)
    return state


def test_wrong_model_is_rejected_before_inference(tmp_path):
    model = tmp_path / "wrong.task"
    model.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        observe([tmp_path / "sample.png"], model)


def test_offline_image_detector_contract(monkeypatch):
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    @contextmanager
    def fake_landmarker(config):
        assert config.base_options.model_asset_buffer == b"local"
        assert config.base_options.model_asset_path is None
        assert config.base_options.delegate == mp.tasks.BaseOptions.Delegate.CPU
        assert config.running_mode == vision.RunningMode.IMAGE
        assert config.num_faces >= 2
        yield SimpleNamespace(detect=lambda image: SimpleNamespace(face_landmarks=[image.width]))

    monkeypatch.setattr(vision.FaceLandmarker, "create_from_options", fake_landmarker)
    with module._detector(b"local") as detect:
        assert detect(np.zeros((5, 30, 3), dtype=np.uint8)[:, ::2]) == [15]


def test_duplicate_mirror_group_and_json(detector, tmp_path):
    path = tmp_path / "正面.png"
    copy, mirror = tmp_path / "copy.png", tmp_path / "mirror.png"
    picture(path)
    copy.write_bytes(path.read_bytes())
    picture(mirror, flip=True)
    rows = observe([path, copy, mirror], detector.model, options={str(copy): {"group": "b"}})
    json.dumps(rows, allow_nan=False)
    assert [row["status"] for row in rows] == ["ok", "duplicate", "duplicate"]
    assert [row["group"] for row in rows] == ["unknown", "b", "unknown"]
    assert len({row["pixel_hash"] for row in rows}) == 1
    assert rows[0]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert rows[2]["sha256"] != rows[0]["sha256"]
    assert len(detector.inputs) == 1
    assert rows[0]["asymmetry_allowed"] is False
    assert rows[0]["source"] == "detector"
    assert all(row["duplicate_of"] == str(path) for row in rows[1:])
    assert all(not any(row["weights"]) for row in rows[1:])
    assert rows[1]["option"]["group"] == "b"
    assert rows[0]["dhash"] == rows[2]["dhash_mirror"]
    assert module.dhash_distance(rows[0], rows[2]) == 0


def test_resized_copy_is_only_a_similarity_hint(detector, tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    image = Image.fromarray(np.tile(np.arange(96, dtype=np.uint8), (72, 1)))
    image.save(a)
    image.resize((48, 36)).save(b)
    first, second = observe([a, b], detector.model)
    assert first["pixel_hash"] != second["pixel_hash"]
    assert first["status"] == second["status"] == "ok"
    assert module.dhash_distance(first, second) == 0
    assert len(first["dhash"]) == len(first["dhash_mirror"]) == 16


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("suffix", [".png", ".tiff"])
def test_full_frame_coordinates_and_inverses(detector, tmp_path, orientation, mirror, suffix):
    path = tmp_path / ("裁切" + suffix)
    original = picture(path, orientation)
    option = {"roi": [3, 4, 12, 16], "mirror": mirror}
    row, = observe([path], detector.model, options={path.name: option})
    frame = read_image(path, option)
    h, w = frame.shape[:2]
    assert row["status"] == "ok"
    assert (row["width"], row["height"]) == (w, h)
    assert (w, h) == ((36, 24) if orientation <= 4 else (24, 36))
    assert row["asymmetry_allowed"]
    left = w - 15 if mirror else 3
    transform = row["transform"]
    np.testing.assert_array_equal(frame, read_image(path, transform))
    np.testing.assert_array_equal(detector.inputs[0], frame[4:20, left:left+12])
    assert transform["roi"] == [left, 4, 12, 16]
    assert transform["orientation"] == orientation
    assert transform["raw_size"] == [36, 24]
    assert row["option"]["roi"] == option["roi"]
    np.testing.assert_allclose(row["xy"][1], [left + 2.5, 15.5])
    raw_to_frame = np.array(transform["raw_to_frame"])
    np.testing.assert_allclose(raw_to_frame @ transform["frame_to_raw"], np.eye(3))
    y, x = np.indices(original.shape[:2])
    u, v, _ = raw_to_frame @ np.array([x.ravel(), y.ravel(), np.ones(x.size)])
    np.testing.assert_array_equal(frame[v.astype(int), u.astype(int)], original.reshape(-1, 3))
    np.testing.assert_allclose(np.array(transform["frame_to_detector"])
                               @ transform["detector_to_frame"], np.eye(3))
    np.testing.assert_allclose(np.array(transform["detector_to_frame"]) @ [2.5, 11.5, 1],
                               [*row["xy"][1], 1])


def test_occlusion_manual_correction_and_iris(detector, tmp_path):
    path = tmp_path / "mask.png"
    picture(path)
    points = face()
    points[4].x = -0.1
    detector.results = [[points]]
    option = {"exclude": ["left_eye", "chin", 33], "corrections": {"1": [11.4, 3.0]}}
    row, = observe([path], detector.model, options={path.name: option})
    assert row["status"] == "ok" and len(row["xy"]) == len(row["weights"]) == 478
    assert row["xy"][1] == [11.4, 3.0]
    assert row["raw_xy"][1] == [8.5, 17.5]
    assert not any(row["weights"][468:])
    assert all(row["weights"][p] == 0 for p in [4, 33, 263, 362, 152])
    assert all(row["weights"][p] > 0 for p in [133, 1, 168])
    assert row["regions"]["left_eye"]["status"] == "被遮挡"
    assert row["regions"]["iris"]["status"] == "仅看外观"
    assert row["external_occlusion_checked"] is False
    assert row["regions"]["nose"]["excluded"]["4"] == "out_of_frame"
    json.dumps(row, allow_nan=False)


def test_covered_jaw_and_exclusion_override_edits(detector, tmp_path):
    path = tmp_path / "profile.png"
    picture(path)
    option = {"exclude": ["jaw", "mouth", "eyes"], "corrections": {152: [11, 7]}}
    row, = observe([path], detector.model, options={path.name: option})
    assert all(row["weights"][i] == 0 for i in (152, 172, 397, 13, 14, 33, 263))
    assert row["weights"][1] == 1
    assert row["regions"]["chin"]["status"] == "被遮挡"
    assert row["xy"][152] == [11, 7]


def test_all_excluded_or_invalid_detection_does_not_block_retry(detector, tmp_path):
    paths = [tmp_path / f"{i}.png" for i in range(4)]
    for path in paths:
        picture(path)
    invalid = face()
    invalid[0].x = float("nan")
    detector.results = [[face()], [invalid], [face()[:468]], [face()]]
    rows = observe(paths, detector.model, options={paths[0].name: {"exclude": ["all"]}})
    assert [r["status"] for r in rows] == ["skip", "error", "error", "ok"]
    assert rows[0]["reason"] == "no_usable_points"
    assert all(not any(r["weights"]) for r in rows[:3])
    json.dumps(rows, allow_nan=False)


def test_absolute_options_precede_basename_and_roundtrip(detector, tmp_path):
    path = tmp_path / "sample.png"
    picture(path, orientation=8)
    group = {"group": "session1", "mirror": True, "roi": [2, 3, 14, 22]}
    settings = {path.name: {"group": "session2"}, str(path.resolve()): group}
    row, = observe([path], detector.model, options=settings)
    assert row["group"] == "session1"
    replay, = observe([path], detector.model, options={path.name: json.loads(json.dumps(row["option"]))})
    assert replay == row


def test_manual_sparse_uses_only_explicit_valid_landmarks(detector, tmp_path, monkeypatch):
    path = tmp_path / "profile.png"
    picture(path)
    edits = {1: [5, 8], 2: [10, 11], 3: [21, 12], 4: [13, 8], 33: [5, 3], 471: [7, 5]}
    option = {"sparse": True, "corrections": edits, "exclude": ["right_eye"]}
    monkeypatch.setattr(module, "_detector", lambda _: pytest.fail("unexpected inference startup"))
    row, = observe([path], detector.model, options={path.name: option})
    assert row["status"] == "ok" and row["source"] == "manual_sparse"
    assert row["option"]["sparse"] and row["raw_xy"] == []
    assert len(row["weights"]) == len(row["xy"]) == 478
    assert np.flatnonzero(row["weights"]).tolist() == [1, 2, 3, 4]
    assert all(p == (edits[i] if 1 <= i <= 4 else [0, 0]) for i, p in enumerate(row["xy"]))
    assert row["regions"]["nose"]["excluded"]["5"] == "not_annotated"
    assert row["regions"]["right_eye"]["status"] == "被遮挡"
    assert not detector.inputs
    replay, = observe([path], detector.model, options={path.name: json.loads(json.dumps(row["option"]))})
    assert replay == row


@pytest.mark.parametrize("edits", [
    {}, {1: [1, 2], 2: [2, 1], 3: [1, 3], 469: [4, 2]},
    {1: [0, 0], 2: [0, 0], 3: [0, 0], 4: [0, 0]},
    {1: [1, 1], 2: [2, 2], 3: [3, 3], 4: [4, 4]},
    {1: [1, 1], 2: [2, 2], 3: [3, 1], 4: [2, 2]},
    {1: [1, 1], 2: [2, 2], 3: [3, 1], 4: [36, 3]},
])
def test_reject_degenerate_sparse_and_continue_with_detector(detector, tmp_path, edits):
    bad, good = tmp_path / "bad.png", tmp_path / "good.png"
    picture(bad)
    picture(good)
    options = {bad.name: {"sparse": True, "corrections": edits}}
    row, automatic = observe([bad, good], detector.model, options=options)
    assert row["status"] == "error" and row["reason"] and not any(row["weights"])
    assert automatic["status"] == "ok" and automatic["source"] == "detector"
    assert len(detector.inputs) == 1


def test_reject_bad_inputs_ambiguous_faces_continue_batch(detector, tmp_path):
    paths = [tmp_path / f"{i}.png" for i in range(7)]
    paths[0].write_bytes(b"")
    paths[1].write_bytes(b"bad bytes")
    for p in paths[3:]:
        picture(p)
    detector.results = [[], [face(), face()], [face(), face()], [face()]]
    options = {p.name: {"roi": [1, 2, 20, 16]} for p in paths[5:]}
    rows = observe(paths, detector.model, options=options)
    assert [r["status"] for r in rows] == ["error"] * 3 + ["skip"] * 3 + ["ok"]
    assert [r["reason"] for r in rows[3:6]] == ["no_face", "multiple_faces", "multiple_faces"]
    assert all(r["reason"] and not any(r["weights"]) for r in rows[:-1])
    assert len(detector.inputs) == 4
    json.dumps(rows, allow_nan=False)


@pytest.mark.parametrize("option", [
    {"mirror": "false"}, {"roi": [-1, 0, 5, 5]}, {"roi": [0, 0, 37, 10]},
    {"sparse": "true"},
    {"roi": [0, 0, 10, 0]}, {"exclude": ["typo"]}, {"exclude": [478]},
    {"corrections": {"1": [np.nan, 3]}}, {"corrections": {"1": [36, 3]}},
])
def test_invalid_overrides_cannot_silently_change_target(detector, tmp_path, option):
    path = tmp_path / "sample.png"
    picture(path)
    row, = observe([path], detector.model, options={str(path): option})
    assert row["status"] == "error" and row["reason"]
    assert not any(row["weights"])
    json.dumps(row, allow_nan=False)
