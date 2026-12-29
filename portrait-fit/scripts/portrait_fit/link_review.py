"""Offline comparison of the original snapshot and its photo-local corrections."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

from . import accents, link_readout, manual, mimic, motion
from .camera import project
from .raster import render
from .review import SKIN as INDEX_SKIN, _frame, _reference


SKIN = Path(__file__).resolve().parents[2] / "assets" / "linkage.html"
_ENTRY = "<!--portrait-fit-linkage-entry-v1-->"
SIZE = 640
FOCUS = {
    "eyes": (33, 133, 362, 263, 159, 386, 145, 374, 118, 347),
    "fold": (48, 278, 98, 327, 64, 294, 36, 266, 205, 425, 61, 291),
    "cheek": (50, 280, 101, 330, 116, 345, 118, 347, 123, 352, 187, 411),
    "mouth": (61, 291, 78, 308, 0, 17, 13, 14, 37, 267, 84, 314),
}
REASONS = dict(
    applied="已应用", no_support="缺少有效依据", insufficient_points="可用测点不足",
    weak_signal="变化太小", ambiguous_direction="变化方向不一致",
    unstable_pose="机位或姿态估计不稳定", no_improvement="投影偏差未减小",
    guard_rejected="未通过安全检查", duplicate_source="重复照片",
    ineligible_source="照片不满足估计条件", source_conflict="照片来源信息冲突",
    edited="手改后未保留此动作", no_change="没有新增变化",
)
_JOINTS = {
    ("lower", "malar"): ("eyes", "cheek", "下睑与颧前"),
    ("malar", "buccal"): ("cheek", "cheek", "颧前与下颊"),
    ("buccal", "alar"): ("cheek", "fold", "下颊与鼻翼"),
    ("alar", "rise"): ("fold", "mouth", "鼻翼与口角"),
    ("buccal", "rise"): ("cheek", "mouth", "下颊与口角"),
}


def _joints(report, parts):
    """Use only confirmed pairs, without assigning an uncertain selfie side."""
    edges = report.get("joint_edges", ())
    labels = []
    for (a, b), (first, second, label) in _JOINTS.items():
        if first not in parts or second not in parts:
            continue
        n = sum([a + side, b + side] in edges for side in (".L", ".R"))
        if n:
            labels.append(label + ("（双侧）" if n == 2 else "（单侧）"))
    return labels


def _reason(code):
    if isinstance(code, str) and code in REASONS:
        return REASONS[code]
    if isinstance(code, str) and re.fullmatch("[a-z][a-z0-9_]{0,63}", code):
        return f"未调整（{code}）"
    return "未记录原因"


def _local(path):
    """Only use ordinary files at the requested location, including on retries."""
    try:
        return (not path.is_symlink() and path.resolve() == path and
                (not path.exists() or (path.is_file() and path.stat().st_nlink == 1)))
    except (OSError, RuntimeError):
        return False


def _publish(path, content, *, previous=None):
    """Replace a complete file, without truncating the previous page on failure."""
    if not _local(path):
        raise ValueError("对照文件位置异常，原件保持不变")
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            temp.write(content)
        if previous is not None and (not _local(path) or path.read_bytes() != previous):
            return
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _connect_index(folder, rows, heldout, cards):
    """Fill one pending slot only in this run's unmodified, matching main page."""
    index, metrics = folder / "index.html", folder / "metrics.json"
    try:
        if not all(_local(p) and p.is_file() for p in (index, metrics)):
            return
        original = index.read_bytes()
        source = original.decode("utf8").replace("\r\n", "\n")
        before, after = INDEX_SKIN.read_text(encoding="utf8").split("__PORTRAIT_DATA__")
        if (before.count(_ENTRY) != 1 or not source.startswith(before)
                or not source.endswith(after) or source.count(_ENTRY) != 1):
            return
        # The writer escapes markup inside every supplied string. Never
        # interpret a title, credit or filename as a placeholder or URL.
        raw = source[len(before):-len(after)]
        if "<" in raw or ">" in raw:
            return
        data = json.loads(raw)
        summary = data["summary"]
        names = {v["id"]: v["name"] for v in (*summary["views"], *summary["skipped"])}
        if (summary["check"] is not heldout or summary["count"] != len(rows)
                or summary != json.loads(metrics.read_text(encoding="utf-8-sig"))
                or len(data["cards"]) != len(summary["views"])
                or names != {f"P{i:02d}": Path(r["path"]).name for i, r in enumerate(rows, 1)}):
            return
    except (OSError, ValueError, TypeError, IndexError, KeyError, RecursionError):
        return
    label = "补照 · 表情联动检查" if heldout else "建模照 · 表情联动对照"
    if not cards:
        note = ("本次没有符合条件且成功对齐的补照，无法进行表情盲评。" if heldout else
                "暂无可对照的建模照，无法进行表情盲评。")
    elif not any(c["ref"] for c in cards):
        note = "原照不可用，当前只能查看灰模。"
    elif not any(c["ref"] and c["snapshot"][0] != c["snapshot"][1] for c in cards):
        note = "有原照的机位没有可见变化。可查看各区的处理记录。"
    else:
        note = ("头形已冻结。补照的神态和形态判断与建模照分开记录。" if heldout else
                "同一机位盲看神态和形态，揭晓后可分别查看眼周、鼻唇、面颊和口周。")
    entry = f'<div id="linkage"><a href="linkage.html">{label} ↗</a><small>{note}</small></div>'
    updated = original.replace(_ENTRY.encode(), entry.encode(), 1)
    _publish(index, updated, previous=original)


def _focus(head, beta, camera, crop, fields):
    """Enclose the same landmarks in every displayed variant with one crop."""
    base = head.deform(beta, camera["expression"])
    points = np.stack([head.anchors(base + field) for field in fields])
    pixels = project(points.reshape(-1, 3), camera["K"], camera["R"], camera["t"])
    uv = (pixels.reshape(*points.shape[:2], 2) + .5 - crop[:2]) / crop[2]
    boxes = {}
    for key, ids in FOCUS.items():
        xy = uv[:, np.isin(head.ids, ids)].reshape(-1, 2)
        if len(xy) < 2:
            continue
        low, high = xy.min(0), xy.max(0)
        side = float(np.clip((high - low).max() + .085, .24, 1.))
        start = np.clip((low + high - side) * .5, 0., 1. - side)
        boxes[key] = [*start.tolist(), side, side]
    return boxes


def _uncalibrated(head, beta, view, row, report, *, heldout):
    """Repeat only the per-image step, without cross-session gains.

    Never rebuild this comparison for a hand edit. Check against the
    retained net coefficients before labelling the difference personal.
    """
    from . import link_solver

    if (report.get("prior_used") is not True or not report.get("prior_delta")
            or not isinstance(report.get("prior_delta"), dict)
            or not isinstance(report.get("coefficients"), dict)):
        return None
    if heldout:
        from . import link_score
        row = link_score.masked(row)
    shared = {k:v for k,v in view.items() if k!="linkage"}
    obs, _ = link_solver.prepare(head, beta, shared, row)
    if obs is None:
        return None
    fields, note = link_solver.finish(head, beta, shared, obs, {})
    if note.get("prior_used"):
        return None
    try:
        stored = report["prior_delta"]
        net = {k:v-note["coefficients"].get(k,0.) for k,v in report["coefficients"].items()}
        if (not all(np.isfinite(x) for x in net.values())
                or {k for k,v in net.items() if abs(v)>1.e-8}!=stored.keys()
                or any(not np.isclose(x,net[k],atol=1.e-10,rtol=0.) for k,x in stored.items())):
            return None
    except (ValueError, TypeError, KeyError, OverflowError):
        return None
    return fields


def _card(folder, head, beta, view, row, report, guide, *, heldout=False, automatic=False):
    from . import linkage

    number = int(view["index"]) + 1
    # Use the regular review's framing and digest-checked local photo link.
    # No image pixels, original landmark coordinates or paths enter the PNGs.
    crop = _frame(head, beta, view)
    photo = [-100 * crop[0] / crop[2], -100 * crop[1] / crop[2],
             100 * row["width"] / crop[2], 100 * row["height"] / crop[2]]
    camera = {k: view[k] for k in ("K", "R", "t", "expression")}
    brows = accents.follow(head, beta, view, guide)
    base = replace(head, V=head.V + mimic.offset(head, view) + motion.offset(head, view))
    parts = {k: d for k, d in linkage.components(head, view).items() if np.any(d)}
    total = linkage.offset(head, view)
    if set(parts) - FOCUS.keys() or not np.allclose(
            sum(parts.values(), np.zeros_like(base.V)), total, rtol=0., atol=1.e-12):
        raise ValueError("四区动作与合计位移不一致")

    # A single active region shares its PNG with the full correction. Identical
    # pixels (including sub-pixel or hidden changes) must not solicit a vote.
    rendered = []

    def paint(delta):
        for saved, previous in rendered:
            if np.array_equal(delta, saved):
                return previous
        model = replace(base, V=base.V + delta)
        png = render(model, beta, camera, crop, SIZE, brows=brows, gaze=view.get("gaze"))
        filename = f"linkage-{number:03d}-{sha256(png).hexdigest()[:16]}.png"
        _publish(folder / filename, png)
        rendered.append((delta, filename))
        return filename

    old, new = paint(np.zeros_like(base.V)), paint(total)
    # Measure the vector sum once. Region peaks may occur at different
    # vertices, and overlapping fields can cancel each other.
    peak_mm = float(np.linalg.norm(total, axis=1).max()) * 10.
    def heatmap(surface, delta):
        from . import link_map
        map_camera = dict(camera, gaze=view.get("gaze"), brows=brows)
        png = link_map.render_map(surface, beta, map_camera, crop, SIZE, delta)
        displacement = f"linkage-map-{number:03d}-{sha256(png).hexdigest()[:16]}.png"
        _publish(folder / displacement, png)
        return displacement

    displacement = heatmap(base, total) if peak_mm>0. else None
    personal = None
    if automatic and parts and report.get("prior_used") is True:
        local = _uncalibrated(head, beta, view, row, report, heldout=heldout)
        if local is not None:
            reference = sum(local.values(), np.zeros_like(base.V))
            difference = total-reference
            peak = 10.*float(np.linalg.norm(difference, axis=1).max())
            if peak>1.e-7:
                effect = {}
                for k in FOCUS:
                    if k in local or k in parts:
                        amount = 10.*float(np.linalg.norm(parts.get(k,0.)-local.get(k,0.), axis=1).max())
                        if amount>1.e-7:
                            effect[k]=amount
                # A difference between two admissible fields might exceed
                # the map's 2 mm scale. The images can still be inspected.
                image = paint(reference)
                visual = heatmap(replace(base,V=base.V+reference),difference) if peak<=2. else None
                personal = dict(image=image, peak_mm=peak, regions=effect, displacement=visual)
    regions = {}
    for key in FOCUS:
        item = report.get("regions", {}).get(key, {})
        part = parts.get(key)
        if part is None:
            reason = item.get("reason") or report.get("reason")
            if reason == "applied":
                reason = "no_change"
            regions[key] = dict(applied=False, reason=_reason(reason), peak_mm=0., image=old)
        else:
            peak = float(np.linalg.norm(part, axis=1).max()) * 10.
            regions[key] = dict(applied=True, reason=_reason("applied"), peak_mm=peak,
                                image=paint(part))
    curve = report.get("regions", {}).get("mouth", {}).get("curve")
    estimated_aperture = ("mouth" in parts and isinstance(curve, dict)
                          and curve.get("mode") == "visible_arc")
    contact = ("mouth" in parts and isinstance(curve, dict) and curve.get("mode") == "lip_contact")
    return dict(id=f"P{number:02d}", ref=_reference(folder, row), photo=photo,
                readout=link_readout.compare(base, beta, view, row, total),
                mirror=bool(row.get("transform", {}).get("mirror")), snapshot=[old, new],
                displacement=displacement, peak_mm=peak_mm, estimated_aperture=estimated_aperture,
                estimated_contact=contact, personal=personal,
                focus=_focus(base, beta, camera, crop, [d for d, _ in rendered]),
                regions=regions, reason=_reason(report.get("reason")),
                joints=_joints(report, parts),
                prior=bool(parts) and report.get("prior_used") is True)


def write(folder, head, result, rows, *, credit=None, guide=None, heldout=False):
    """Write the linked views, then connect the pending entry on a new main page."""
    folder = Path(folder).absolute()
    if folder.resolve() != folder:
        raise ValueError("对照目录不能重定向")
    if folder.name == "review":
        run = folder.parent / "run.json"
        if ((folder.parent / "result.json").exists()
                or (run.exists() and (not _local(run) or
                    json.loads(run.read_text(encoding="utf-8-sig")).get("status") == "ready"))):
            raise ValueError("已完成的对照记录不能覆盖")
    folder.mkdir(parents=True, exist_ok=True)
    current = manual.overlay(head, result)
    reports = {r["index"]: r for r in (result.get("linkage") or {}).get("views", [])}
    views = {v["index"]: v for v in result["views"]}
    if len(views) != len(result["views"]) or any(i < 0 or i >= len(rows) for i in views):
        raise ValueError("四区对照页的照片编号无效或重复")
    cards = [_card(folder, current, result["beta"], views[i], rows[i], reports.get(i, {}), guide,
                   heldout=heldout, automatic=result.get("method")=="joint")
             for i in sorted(views)]
    scope = (dict(context="linkage_check_photo_review", header="补照 · 冻结头形检查",
                  reference="检查补照", footer="本页仅检查补照。两侧共用冻结头形，补照判断与建模照反馈分开保存。")
             if heldout else
             dict(context="linkage_fit_photo_review", header="建模照 · 静态表情对照",
                  reference="建模参考照", footer="本页只回看参与建模的照片，无法检验其他拍摄角度。"))
    payload = json.dumps(dict(cards=cards, credit=credit, **scope,
                              manual=result.get("method") == "manual"), ensure_ascii=False,
                         allow_nan=False, separators=(",", ":"))
    safe = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    page = SKIN.read_text(encoding="utf8").replace("__LINKAGE_DATA__", safe)
    _publish(folder / "linkage.html", page.encode("utf8"))
    _connect_index(folder, rows, heldout, cards)
    return dict(views=len(cards), reference_views=sum(bool(c["ref"]) for c in cards),
                changed_views=sum(c["snapshot"][0] != c["snapshot"][1] for c in cards))
