"""Optional label-hidden comparison with one symmetric camera per observed view."""
import json
from pathlib import Path
import re

import numpy as np

from .raster import render
from .review import _frame, _reference

TEMPLATE = Path(__file__).resolve().parents[2] / "assets" / "pair.html"


def shared_pose(first, second):
    """Visual aid only. Do not feed this midpoint back into camera fitting or scores."""
    rotations = [np.asarray(v["R"], float) for v in (first, second)]
    # Project the rotation mean onto SO(3). Ambiguous antipodal views do not qualify.
    u, singular, vt = np.linalg.svd(rotations[0] + rotations[1])
    if singular[-1] < 1e-6 or np.linalg.det(u @ vt) < 0:
        raise ValueError("两版机位方向不相容")
    view = {"R": u @ vt}
    for key in ("K", "t", "expression"):
        view[key] = (np.asarray(first[key], float) + np.asarray(second[key], float)) * .5
    return view


def write_pair(folder, versions, rows, models):
    """Render only a common set of valid photos. No scores or point arrays in this page."""
    if (len(versions) != 2 or len(models) != 2 or versions[0] == versions[1] or
            not all(re.fullmatch(r"v[0-9]{3,8}", name) for name in versions)):
        raise ValueError("盲评需要两个不同的有效版本")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    views = [{v["index"]:v for v in group} for _, _, group in models]
    cards = []
    for i, row in enumerate(rows):
        if row["status"] != "ok" or not all(i in table for table in views):
            continue
        ref = _reference(folder, row)
        if not ref:
            continue
        try:
            view = shared_pose(views[0][i], views[1][i])
            frames = [_frame(head, beta, view) for head, beta, _ in models]
            x, y = np.min(np.array(frames)[:, :2], axis=0)
            side = max(max(px+w-x, py+w-y) for px,py,w in frames)
            crop = [float(x), float(y), float(side)]
            images = [render(head, beta, view, crop, 720) for head, beta, _ in models]
        except (ValueError, np.linalg.LinAlgError):
            continue
        names = [f"pair-{i+1:03d}-{slot}.png" for slot in (0, 1)]
        for name, data in zip(names, images):
            (folder/name).write_bytes(data)
        rect = [-100*x/side, -100*y/side, 100*row["width"]/side, 100*row["height"]/side]
        cards.append(dict(id=f"P{i+1:02d}", ref=ref, photo=rect, images=names,
                          mirror=bool(row["transform"].get("mirror"))))
    if cards:
        data = json.dumps(dict(versions=versions,cards=cards),ensure_ascii=False,allow_nan=False)
        data = data.replace("&","\\u0026").replace("<","\\u003c").replace(">","\\u003e")
        template = TEMPLATE.read_text(encoding="utf8")
        (folder/"pair.html").write_text(template.replace("__PAIR_DATA__",data),encoding="utf8")
    return len(cards)

