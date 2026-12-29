"""Compare the actual 0.2 head with the 0.3 layers, at the same photo cameras."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from . import accents, mimic
from .camera import project
from .raster import render


SKIN = Path(__file__).resolve().parents[2] / "assets" / "tissue.html"
LABELS = dict(arch="颧弓侧宽", orbital="眶下", malar="颧前", buccal="下颊", chin_pad="颏垫")
SIGNALS = ("mouth", "cheeks", "lower_lids", "transition", "lip_seam")
FOCUS = {
    "upper": (33, 263, 145, 374, 153, 380, 50, 280, 101, 330, 118, 347),
    "middle": (48, 278, 98, 327, 64, 294, 36, 266, 205, 425, 61, 291, 17, 13, 14),
    "lower": (58, 288, 172, 397, 136, 365, 152, 175, 187, 411, 61, 291),
}
REASONS = dict(
    accepted="已调整", excluded="本次未选", weak_support="有效机位不足",
    little_signal="变化太小", inconsistent="多张照片的方向不一致",
    regression="局部偏差可能增大", limit="超过位移上限",
    geometry="未通过几何检查", visibility="会减少可见测点",
    indirect="随相邻颧前区平滑过渡，未单独估计眶下形状",
    single_session="只有一组拍摄，支持较弱", no_signal="没有可用的变化信号",
    occluded="受遮挡影响", unstable="不同机位的估计不稳定",
)


def _regions(tissue):
    # Never send the full model, solver diagnostics or motion offsets to the page.
    result = {}
    for key in LABELS:
        item = tissue.get("regions", {}).get(key)
        if item:
            result[key] = dict(reason=str(item["reason"]), views=int(item.get("views", 0)),
                               groups=int(item.get("groups", 0)), peak_mm=float(item.get("peak_mm", 0.)))
            if "depth" in item:
                result[key]["depth"] = bool(item["depth"])
    return result


def _notes(summary):
    lines = []
    if not summary["applied"]:
        lines.append("本次未调整中性脸型。")
    for key, item in summary["regions"].items():
        reason = item["reason"]
        why = REASONS.get(reason, "保留原形")
        size = item["peak_mm"]
        shift = "不足 0.01" if 0. < size < .01 else f"{size:.2f}"
        moved = reason in ("accepted", "single_session", "indirect") and size > 0 and summary["applied"]
        change = f"　最大位移 {shift} 毫米" if moved else ""
        depth = ""
        if "depth" in item and moved:
            depth = "　深度有独立斜拍支持" if item["depth"] else "　仅平面调整"
        lines.append(f'{LABELS[key]}　{why}　{item["views"]} 张照片 · {item["groups"]} 组{depth}{change}')
    lines.append("毫米表示模型上的位移，不能据此推断本人的软组织厚度。")
    lines.append(f'共 {summary["views"]} 个机位，其中 {summary["motion_views"]} 个加入了新的静态表情修正。')
    return lines


def _focus(head, beta, view, crop, pose):
    """Use the original neutral and posed anchors for one square per photo and area."""
    neutral = head.deform(beta)
    posed = head.deform(beta, view["expression"]) + pose
    anchors = np.vstack([head.anchors(neutral), head.anchors(posed)])
    pixels = project(anchors, view["K"], view["R"], view["t"])
    uv = (pixels + .5 - np.asarray(crop[:2])) / crop[2]
    ids = np.tile(head.ids, 2)
    result = {}
    for name, region in FOCUS.items():
        xy = uv[np.isin(ids, region)]
        if len(xy) < 2:
            continue
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        side = float(np.clip(np.max(hi - lo) + .09, .25, 1.))
        origin = np.clip((lo + hi - side) * .5, 0., 1. - side)
        result[name] = [*origin.tolist(), side, side]
    return result


def write(folder, title, tissue, cards, frames, before, after, beta, guide, size, credit=None):
    """Render only static pairs. The caller has already validated the local references."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    applied = bool(tissue["applied"])
    variants = []
    for card, (view, crop) in zip(cards, frames, strict=True):
        number = int(view["index"]) + 1
        # Keep the fitted expression basis for snapshots only. Explicitly remove
        # per-image actions from the renderer input so none can be applied twice.
        camera = {key: view[key] for key in ("K", "R", "t")}
        neutral = dict(camera, expression=np.zeros(len(before.dE)))
        photo = dict(camera, expression=view["expression"])
        pose = mimic.offset(before, view)
        brows = accents.follow(before, beta, view, guide)
        look = dict(brows=brows, gaze=view.get("gaze"))
        added = None
        if view.get("motion") is not None:
            from .motion import offset
            delta = offset(after, view)
            if np.any(delta):
                added = delta

        def paint(slot, head, camera_view, **options):
            name = f"tissue-{number:03d}-{slot}.png"
            (folder / name).write_bytes(render(head, beta, camera_view, crop, size, **options))
            return name

        old = paint(0, before, neutral)
        new = paint(1, after, neutral) if applied else old
        original = paint(2, replace(before, V=before.V + pose), photo, **look)
        posed = replace(after, V=after.V + pose)
        fixed = paint(3, posed, photo, **look) if applied else original
        final = (paint(4, replace(posed, V=posed.V + added), photo, **look)
                 if added is not None else fixed)
        signals = (view.get("motion") or {}).get("signals") or {}
        variants.append(dict(id=f"P{number:02d}", ref=card["ref"], mirror=bool(card["mirror"]),
                             photo=card["photo"], neutral=[old, new], snapshot=[original, final],
                             focus=_focus(before, beta, view, crop, pose),
                             signals=[key for key in SIGNALS if added is not None and key in signals],
                             fixed=fixed, motion=added is not None))

    summary = dict(applied=applied, regions=_regions(tissue), views=len(variants),
                   reference_views=sum(bool(c["ref"]) for c in variants),
                   motion_views=sum(c["motion"] for c in variants))
    payload = json.dumps(dict(title=title, credit=credit, applied=applied, cards=variants,
                              notes=_notes(summary)), ensure_ascii=False, allow_nan=False,
                         separators=(",", ":"))
    safe = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    page = SKIN.read_text(encoding="utf8").replace("__TISSUE_DATA__", safe)
    (folder / "tissue.html").write_text(page, encoding="utf8")
    return summary
