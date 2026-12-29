"""Local MediaPipe observations. All persisted coordinates are full-frame pixel centres.

The detector only proposes points. Geometry weights are binary eligibility masks.
No visibility, external occlusion, camera calibration or identity is inferred here.
"""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path

import numpy as np

from .image_io import decode_photo, dhash_distance, difference_hashes, pixel_hash, read_image

__all__ = ["observe", "read_image", "dhash_distance"]
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
N_POINTS = 478


@contextmanager
def _detector(buffer):
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    base = mp.tasks.BaseOptions(model_asset_buffer=buffer, delegate=mp.tasks.BaseOptions.Delegate.CPU)
    config = vision.FaceLandmarkerOptions(
        base_options=base, running_mode=vision.RunningMode.IMAGE, num_faces=2,
    )
    with vision.FaceLandmarker.create_from_options(config) as landmarker:
        def detect(rgb):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            return landmarker.detect(image).face_landmarks
        yield detect


def _regions():
    """Use MediaPipe's subject-side labels. Only claim sides when mirror is known."""
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as connections

    def indices(name):
        edges = getattr(connections, "FACE_LANDMARKS_" + name)
        return {point for edge in edges for point in (edge.start, edge.end)}

    # Connection graphs describe edges intended for drawing. Some independent
    # anatomical anchors are outside these graphs and need explicit masks.
    chin = {148, 149, 150, 152, 175, 176, 199, 200, 377, 378, 379, 400}
    jaw = {58, 132, 136, 172, 288, 361, 365, 397}
    groups = {
        "left_eye": indices("LEFT_EYE"), "right_eye": indices("RIGHT_EYE"),
        "left_brow": indices("LEFT_EYEBROW"), "right_brow": indices("RIGHT_EYEBROW"),
        "nose": indices("NOSE") | {49, 60, 129, 279, 290, 358}, "lips": indices("LIPS"),
        "forehead": {8, 9, 10, 151},
        "cheeks": {36, 50, 101, 116, 118, 123, 187, 205, 266, 280, 330, 345, 347, 352, 411, 425},
        "chin": chin, "jaw": jaw, "oval_upper": indices("FACE_OVAL") - chin - jaw,
        "iris": set(range(468, N_POINTS)),
    }
    groups["face"] = set(range(N_POINTS)).difference(*groups.values())
    return groups


def _point_id(value):
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 0 <= value < N_POINTS:
        raise ValueError(f"invalid landmark index: {value}")
    return value


def _exclusions(items, regions):
    if not isinstance(items, (list, tuple)):
        raise ValueError("exclude must be a list of regions or point numbers")
    aliases = {
        "eyes": ("left_eye", "right_eye"), "brows": ("left_brow", "right_brow"),
        "mouth": ("lips",), "jaw": ("jaw", "chin"), "oval": ("chin", "jaw", "oval_upper"),
        "cheek": ("cheeks",), "all": tuple(regions),
    }
    excluded = set()
    for item in items:
        if item in aliases:
            for key in aliases[item]:
                excluded.update(regions[key])
        elif item in regions:
            excluded.update(regions[item])
        else:
            excluded.add(_point_id(item))
    return excluded


def _corrections(items, width, height):
    if not isinstance(items, dict):
        raise ValueError("corrections must map point numbers to [x,y]")
    corrected = {}
    for key, value in items.items():
        point = _point_id(key)
        xy = np.asarray(value, dtype=float)
        if (xy.shape != (2,) or not np.isfinite(xy).all()
                or not (0 <= xy[0] <= width - 1 and 0 <= xy[1] <= height - 1)):
            raise ValueError(f"invalid correction for point {point}")
        corrected[str(point)] = xy.tolist()
    return corrected


def _region_reports(groups, weights, reasons, corrected, *, sparse=False):
    reports = {}
    for name, points in groups.items():
        ids = sorted(points)
        usable = [i for i in ids if weights[i]]
        excluded = {str(i): reasons[i] for i in ids if i in reasons}
        if usable:
            status = "可测量"
        elif all(reasons[i] == "manual_exclusion" for i in ids):
            status = "被遮挡"
        elif name == "iris" and "appearance_only" in excluded.values():
            status = "仅看外观"
        else:
            status = "待判断"
        reports[name] = {
            "status": status, "indices": ids, "usable": usable, "excluded": excluded,
            "manual": [i for i in ids if str(i) in corrected],
            "basis": "explicit manual points only" if sparse else "in-frame detector candidates and explicit user edits",
        }
    return reports


def _measure_sparse(row, groups, excluded, corrected):
    """Sparse coordinates are already in the corrected full frame, independent of ROI."""
    xy = np.zeros((N_POINTS, 2), dtype=float)
    reasons = dict.fromkeys(range(N_POINTS), "not_annotated")
    for key, value in corrected.items():
        i = int(key)
        if i in groups["iris"]:
            reasons[i] = "appearance_only"
        elif i not in excluded:
            xy[i] = value
            del reasons[i]
    reasons.update({i: "manual_exclusion" for i in excluded})
    weights = [0 if i in reasons else 1 for i in range(N_POINTS)]
    points = np.unique(xy[np.flatnonzero(weights)], axis=0)
    if len(points) < 4 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise ValueError("sparse requires at least four distinct non-collinear usable points")
    row.update(status="ok", xy=xy.tolist(), raw_xy=[], weights=weights,
               regions=_region_reports(groups, weights, reasons, corrected, sparse=True))


def _measure(row, face, groups, excluded, corrected):
    x, y, w, h = row["transform"]["roi"]
    normalized = np.asarray([(p.x, p.y) for p in face], dtype=float)
    if normalized.shape != (N_POINTS, 2) or not np.isfinite(normalized).all():
        raise ValueError("invalid_landmarks")
    with np.errstate(over="raise", invalid="raise"):
        xy = normalized * [w, h] + [x - 0.5, y - 0.5]
    row["raw_xy"] = xy.tolist()
    reasons = {}
    for i, (u, v) in enumerate(xy):
        if not (-0.5 <= u < row["width"] - 0.5 and -0.5 <= v < row["height"] - 0.5):
            reasons[i] = "out_of_frame"
        elif not (x - 0.5 <= u < x + w - 0.5 and y - 0.5 <= v < y + h - 0.5):
            reasons[i] = "out_of_roi"
    for key, value in corrected.items():
        xy[int(key)] = value
        reasons.pop(int(key), None)
    reasons.update({i: "appearance_only" for i in groups["iris"]})
    reasons.update({i: "manual_exclusion" for i in excluded})
    weights = [0 if i in reasons else 1 for i in range(N_POINTS)]
    row.update(xy=xy.tolist(), weights=weights,
               regions=_region_reports(groups, weights, reasons, corrected))
    if any(weights):
        row.update(status="ok", reason="")
    else:
        row.update(status="skip", reason="no_usable_points")


def _observe_one(row, path, option, detect, groups, seen):
    sparse = option.get("sparse", False)
    if not isinstance(sparse, bool):
        raise ValueError("sparse must be true or false")
    if sparse:
        row.update(source="manual_sparse", detector=None)
    group = option.get("group") or "unknown"
    if not isinstance(group, str):
        raise ValueError("group must be a string")
    row["group"] = group
    data = path.read_bytes()
    row["sha256"] = sha256(data).hexdigest()
    rgb, transform = decode_photo(data, option)
    height, width = rgb.shape[:2]
    row.update(width=width, height=height, transform=transform,
               asymmetry_allowed=transform["mirror"] is not None, pixel_hash=pixel_hash(rgb))
    row["dhash"], row["dhash_mirror"] = difference_hashes(rgb)
    items = option.get("exclude", [])
    excluded = _exclusions(items, groups)
    corrected = _corrections(option.get("corrections", {}), width, height)
    row["option"] = {
        "group": group, "mirror": transform["mirror"], "roi": transform["input_roi"],
        "exclude": list(items), "corrections": corrected, "sparse": sparse,
    }
    key = row["pixel_hash"]
    if key in seen:
        row.update(status="duplicate", reason="same_pixels_or_flip", duplicate_of=seen[key])
        return
    if sparse:
        _measure_sparse(row, groups, excluded, corrected)
    else:
        x, y, w, h = transform["roi"]
        faces = detect(rgb[y:y+h, x:x+w])
        if len(faces) != 1:
            row.update(status="skip", reason="multiple_faces" if faces else "no_face")
            return
        _measure(row, faces[0], groups, excluded, corrected)
    if row["status"] == "ok":
        seen[key] = row["path"]


def observe(paths, model_path, *, options=None):
    """Return one JSON-compatible record per path. A wrong model fails the whole job.

    Options use the supplied path, absolute path or basename as a key. Each value may
    set group, mirror (true / false / null / "unknown"), roi ([x,y,w,h] after EXIF,
    before mirror), exclude (regions or point numbers), and corrections (point number
    to [x,y] after EXIF and mirror). An explicit exclusion always wins over an edit.
    Exclude a named region, or use eyes, brows, mouth, jaw (includes chin), oval
    (entire perimeter) or all. The face region holds the remaining interior points.
    Set sparse=True to bypass inference and use only corrections. Supply at least
    four distinct non-collinear points after exclusions and iris removal.
    """
    buffer = Path(model_path).read_bytes()
    if sha256(buffer).hexdigest() != MODEL_SHA256:
        raise ValueError("face_landmarker.task SHA-256 mismatch")
    import mediapipe as mp

    config = {Path(key): value for key, value in (options or {}).items()}
    groups = _regions()
    seen = {}
    rows = []
    with ExitStack() as stack:
        detector = None

        def detect(rgb):
            nonlocal detector
            if detector is None:
                detector = stack.enter_context(_detector(buffer))
            return detector(rgb)

        for source in paths:
            path = Path(source)
            row = {
                "path": str(source), "sha256": None, "pixel_hash": None, "group": "unknown",
                "width": None, "height": None, "xy": [], "raw_xy": [], "weights": [0] * N_POINTS,
                "status": "error", "reason": "", "transform": {}, "regions": {}, "option": {},
                "asymmetry_allowed": False, "external_occlusion_checked": False, "source": "detector",
                "detector": {"mediapipe": mp.__version__, "model_sha256": MODEL_SHA256,
                             "mode": "IMAGE", "delegate": "CPU"},
            }
            try:
                option = config.get(path.resolve(), config.get(path, config.get(Path(path.name), {})))
                _observe_one(row, path, option, detect, groups, seen)
            except Exception as error:
                # A damaged photo, invalid per-file setting or detector failure
                # must not discard successful observations from other photos.
                row["reason"] = f"{type(error).__name__}: {error}"
            rows.append(row)
    return rows
