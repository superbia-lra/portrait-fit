"""Synthetic frames and numerical archives only. No detector or identity model."""
from copy import deepcopy
from hashlib import sha256

import cv2
import numpy as np
from PIL import Image
import pytest

from portrait_fit import tissue_sources as sources
from portrait_fit.image_io import decode_photo, difference_hashes, pixel_hash


def views(*indices):
    return [{"index": i} for i in indices]


def test_transitive_match_uses_both_hashes_and_preserves_order_and_inputs():
    rows = [dict(sha256="same", pixel_hash="p"), dict(sha256="same", pixel_hash="q"),
            dict(sha256="other", pixel_hash="q"), {}, {}]
    poses = views(4, 2, 0, 3, 0)
    snap = deepcopy((rows, poses))
    kept, dropped = sources.select(rows, poses)
    assert kept == views(4, 0, 3) and kept[1] is poses[2]
    assert dropped == {2: "duplicate_source"}
    assert (rows, poses) == snap
    assert sources.select(rows, views(2)) == (views(2), {})


def scene(seed):
    pixels = np.random.default_rng(seed).integers(0, 251, (96, 144, 3), np.uint8)
    return cv2.resize(pixels, (864, 576), interpolation=cv2.INTER_CUBIC)


def snapshot(path, image, group):
    Image.fromarray(image).save(path, quality=86)
    data = path.read_bytes()
    rgb, transform = decode_photo(data, {})
    dhash, flipped = difference_hashes(rgb)
    return dict(status="ok", path=str(path), group=group, sha256=sha256(data).hexdigest(),
                width=rgb.shape[1], height=rgb.shape[0], pixel_hash=pixel_hash(rgb),
                transform=transform, dhash=dhash, dhash_mirror=flipped)


@pytest.mark.parametrize("unknown", [False, True])
def test_reencoded_and_cropped_mirror_never_create_extra_angles(tmp_path, unknown):
    image = scene(83)
    crop = cv2.resize(image[75:495, 100:730, :][:, ::-1], (480, 320))
    original = snapshot(tmp_path/"a.png", image, "one")
    mirror = snapshot(tmp_path/"b.jpg", crop, "two")
    resaved = snapshot(tmp_path/"c.jpg", image, "three")
    fresh = snapshot(tmp_path/"d.png", scene(27), "four")
    # The crop is too different for the metadata-only fallback. A dHash
    # collision on a genuinely different frame must not override its pixels.
    assert not sources.same_source(original, mirror)
    fresh.update(dhash=original["dhash"], dhash_mirror=original["dhash_mirror"])
    rows = [original, mirror, resaved, fresh]
    if unknown:
        for row, label in zip(rows, (" UnKnOwN ", None, "", "unknown"), strict=True):
            row["group"] = label
    poses = [dict(index=i, yaw=y) for i, y in enumerate((34, -34, 40, -20))]
    assert sources.select(rows, poses) == (
        [poses[0], poses[3]], {1: "duplicate_source", 2: "duplicate_source"})
    original.update(status="skip", reason="no_usable_points", option={"exclude": ["all"]})
    assert sources.select(rows, views(1, 3)) == (views(3), {1: "source_conflict"})


def test_same_group_different_angles_do_not_require_feature_extraction(monkeypatch, tmp_path):
    def unexpected(*args):
        pytest.fail("same-session angles do not need a cross-session crop check")
    monkeypatch.setattr(sources.FrameCheck, "compare", unexpected)
    rows = [dict(group=g, path=str(tmp_path/str(i)), sha256=str(i), dhash="f0")
            for i, g in enumerate((" Day A ", "day a"))]
    poses = [{"index": 0, "yaw": -30}, {"index": 1, "yaw": 30}]
    assert sources.select(rows, poses) == (poses, {})


def test_same_session_masked_crop_blocks_unmasked_original_in_either_order(tmp_path):
    raw = scene(65)
    plain = snapshot(tmp_path/"plain.png", raw, "same")
    hidden = snapshot(tmp_path/"hidden.jpg", raw[50:490, 90:730, :][:, ::-1], " SAME ")
    other = snapshot(tmp_path/"other.png", scene(16), "same")
    hidden.update(option={"exclude": ["left_eye"]})
    for i, rows in enumerate(([plain, hidden, other], [hidden, plain, other])):
        assert sources.select(rows, views(i, 2)) == (views(2), {i: "source_conflict"})


def test_fallback_hash_chain_propagates_conflicting_edits_without_originals():
    rows = [dict(group="one", dhash="fff0", weights=[1, 1]),
            dict(group="two", dhash_mirror="fffc", pixel_hash="alias", weights=[1, 1]),
            dict(group="two", pixel_hash="alias", weights=[1, 0])]
    assert sources.select(rows, views(0)) == ([], {0: "source_conflict"})


def test_unavailable_originals_use_known_hashes_without_discarding_other_poses(tmp_path):
    rows = [dict(group="A", path=str(tmp_path/"missing"), sha256="one", dhash="fc176ac098765432"),
            dict(group="B", path=str(tmp_path/"gone"), sha256="two", dhash_mirror="fc176ac098765433"),
            dict(group="C", dhash="unavailable"), dict(group="D"), dict(group="E", crop_hash="crop"),
            dict(group="F", crop_hash="crop")]
    assert sources.select(rows, views(*range(6))) == (
        views(0, 2, 3, 4), {1: "duplicate_source", 5: "duplicate_source"})


def test_unknown_missing_originals_use_mirror_hash_without_assuming_independence():
    rows = [dict(group="unknown", dhash="287ef3c8ce715c12"),
            dict(group=" UNKNOWN ", dhash_mirror="287ef3c8ce715c10"),
            dict(dhash="2d51fbc6dd07cb42"), {}]
    assert sources.select(rows, views(0, 1, 2, 3)) == (
        views(0, 2, 3), {1: "duplicate_source"})


@pytest.mark.parametrize("modified", [
    {"option": {"exclude": ["cheeks"]}},
    {"option": {"corrections": {"1": [20, 50]}}},
    {"transform": {"mirror": True}},
    {"transform": {"mirror": False, "input_roi": [0, 1, 70, 90]}},
    {"weights": [1, 0, 1]},
])
def test_conflict_removes_both_sources_even_when_masked_one_has_no_pose(modified):
    base = dict(status="ok", pixel_hash="identical", transform={"mirror": False},
                weights=[1, 1, 1], width=100, height=100)
    masked = dict(base, **modified)
    for rows in ([base, masked], [masked, base]):
        assert sources.select(rows, views(0, 1)) == (
            [], {0: "source_conflict", 1: "source_conflict"})
        assert sources.select(rows, views(0)) == ([], {0: "source_conflict"})


def test_placeholder_is_not_a_measurement_but_explicit_exclusion_is_binding():
    a = dict(sha256="frame", weights=[1, 1], status="ok")
    alias = dict(a, status="duplicate", weights=[0, 0])
    sparse = dict(status="ok", source="manual_sparse")
    rows = [a, alias, sparse]
    assert sources.select(rows, views(0, 1, 2)) == (
        views(0), {1: "ineligible_source", 2: "ineligible_source"})
    alias["option"] = {"exclude": ["all"]}
    assert sources.select(rows, views(0)) == ([], {0: "source_conflict"})
    assert sources.select(rows, []) == ([], {})


def test_mirrored_detector_window_and_original_window_must_agree():
    base = dict(sha256="frame", width=100, height=80,
                option={"mirror": True, "roi": [10, 2, 60, 70]})
    alias = dict(base, transform={"mirror": True, "roi": [30, 2, 60, 70]})
    assert sources.select([base, alias], views(0, 1)) == (views(0), {1: "duplicate_source"})
    alias["transform"]["roi"][0] = 15
    assert sources.select([base, alias], views(0)) == ([], {0: "source_conflict"})


def test_excluded_source_cannot_be_revived_from_an_earlier_pose():
    a = dict(pixel_hash="same", status="ok", option={"exclude": ["eyes"]})
    removed = dict(a, status="skip", reason="no_usable_points")
    assert sources.select([a, removed], views(0)) == ([], {0: "source_conflict"})
