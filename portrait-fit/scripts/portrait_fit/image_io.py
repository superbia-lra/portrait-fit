"""Offline photo decoding and pixel-centre transforms shared by detection and review."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def _decode(data, mirror):
    if not data:
        raise ValueError("empty_image")
    if mirror == "unknown":
        mirror = None
    if mirror is not None and not isinstance(mirror, bool):
        raise ValueError("mirror must be true, false or unknown")
    with Image.open(BytesIO(data)) as source:
        orientation = source.getexif().get(274, 1)
        if orientation not in range(1, 9):
            raise ValueError("invalid EXIF orientation")
        upright = ImageOps.exif_transpose(source).convert("RGB")
        if mirror:
            upright = ImageOps.mirror(upright)
        rgb = np.asarray(upright)

    # Pillow's TIFF decoder may already report upright dimensions before load.
    # Recover the stored axes from the actual once-transposed frame for every codec.
    w, h = upright.size[::-1] if orientation >= 5 else upright.size
    # EXIF stores a raw-pixel -> upright-pixel permutation. A flip of W
    # pixel centres 0,...,W-1 translates by W-1, even after transposition.
    dx, dy = w - 1, h - 1
    axes = {
        1: ((1, 0, 0), (0, 1, 0)),
        2: ((-1, 0, dx), (0, 1, 0)),
        3: ((-1, 0, dx), (0, -1, dy)),
        4: ((1, 0, 0), (0, -1, dy)),
        5: ((0, 1, 0), (1, 0, 0)),
        6: ((0, -1, dy), (1, 0, 0)),
        7: ((0, -1, dy), (-1, 0, dx)),
        8: ((0, 1, 0), (-1, 0, dx)),
    }
    forward = np.array([*axes[orientation], (0, 0, 1)])
    if mirror:
        forward = np.array([[-1, 0, upright.width - 1], [0, 1, 0], [0, 0, 1]]) @ forward
    transform = {
        "raw_size": [w, h], "orientation": orientation, "mirror": mirror,
        "distortion": "unknown",
        "raw_to_frame": forward.tolist(), "frame_to_raw": np.linalg.inv(forward).tolist(),
    }
    return rgb, transform


def read_image(path, option=None):
    """Return the full RGB uint8 frame of an observation, never its detection crop.

    Pass the original option or the saved row["transform"] for identical orientation.
    """
    rgb, _ = _decode(Path(path).read_bytes(), (option or {}).get("mirror"))
    return rgb


def decode_photo(data, option):
    """Decode one immutable byte snapshot. ROI is specified in upright, pre-mirror pixels."""
    rgb, transform = _decode(data, option.get("mirror"))
    height, width = rgb.shape[:2]
    roi = option.get("roi")
    if roi is None:
        roi = [0, 0, width, height]
    if (not isinstance(roi, (list, tuple)) or len(roi) != 4
            or any(type(v) is not int for v in roi)):
        raise ValueError("roi must be four integers [x,y,w,h]")
    x, y, w, h = roi
    if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
        raise ValueError("roi is empty or out of frame")
    if transform["mirror"]:
        x = width - x - w
    transform.update({
        "input_roi": list(roi), "roi": [x, y, w, h], "scale": [1, 1],
        "frame_to_detector": [[1, 0, -x], [0, 1, -y], [0, 0, 1]],
        "detector_to_frame": [[1, 0, x], [0, 1, y], [0, 0, 1]],
    })
    return rgb, transform


def pixel_hash(rgb):
    """Match exact decoded copies including horizontal flips, with dimensions bound."""
    def digest(frame):
        state = sha256(str(frame.shape).encode("ascii"))
        state.update(np.ascontiguousarray(frame))
        return state.hexdigest()

    return min(digest(rgb), digest(rgb[:, ::-1]))


def difference_hashes(rgb):
    """Two 64-bit dHashes. Compute both before reduction to preserve ties on flips."""
    def digest(gray):
        tiny = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
        return np.packbits(tiny[:, 1:] > tiny[:, :-1]).tobytes().hex()

    image = Image.fromarray(rgb).convert("L")
    return digest(image), digest(ImageOps.mirror(image))


def dhash_distance(a, b):
    """Minimum Hamming distance (0..64) across both orientations of two observations.

    A small value suggests checking for copies. Even zero cannot prove duplication.
    """
    keys = ("dhash", "dhash_mirror")
    return min((int(a[i], 16) ^ int(b[j], 16)).bit_count() for i in keys for j in keys)
