"""Bind external appearance work to read-only, completed photo solves."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from . import linkage, manual, mimic, motion, review, scene, store, workflow
from .head import load_head
from . import look_beard, look_marks, look_sample as sample, look_skin as skin, look_whiskers
from .detail_guard import _LIDS, _LIPS, _LIP_BORDERS

CHECK_ERROR = "补照检查与该版不匹配，或检查记录不完整"
BAD_ANCHOR = "取色需选择已有机位的清晰建模照，如 P01，不接受检查照"
BAD_VIEWS = "机位须为本版有效且不重复的建模照编号，或单独使用 all"


@dataclass
class Source:
    code: str
    view: dict
    rows: list

    @property
    def row(self):
        return self.rows[self.view["index"]]


def _sources(views, rows, prefix="P"):
    return [Source(f"{prefix}{v['index']+1:02d}", v, rows) for v in views]


def _rows(root, folder):
    values = store.load(folder/"observations.json")
    for row in values:
        for k in ("path", "duplicate_of"):
            if str(row.get(k, "")).replace("\\", "/").startswith("//"):
                raise ValueError("外观复核只读取本地原件")
    return workflow._restore(root, values)


def _checked(root, folder, check_id, head, sol, proof):
    """Replay the frozen expression test. A check can only supply camera and action."""
    if not re.fullmatch(r"c[0-9a-f]{12}", check_id):
        raise ValueError("检查编号无效")
    path = store._inside(root, Path("checks") / check_id)
    if path != root/"checks"/check_id or "linkage" not in sol:
        raise ValueError(CHECK_ERROR)
    paths = ["result.json", "freeze.json", "observations.json",
             "review/expression-metrics.json", "review/linkage.html"]
    for name in paths:
        item = store._inside(path, name)
        if item != path/name or not item.is_file():
            raise ValueError(CHECK_ERROR)
        proof[item] = store.digest(item)
    freeze = store.load(path/"freeze.json")
    done = store.load(path/"result.json")
    versions = freeze.get("versions", {})
    if (done.get("check_id") != check_id or freeze.get("check_id") != check_id
            or freeze.get("project_id") != store.state(root)["project_id"]
            or not versions or list(versions)[-1] != folder.name
            or done.get("versions") != list(versions)
            or freeze.get("observations") != proof[path/"observations.json"]
            or done.get("freeze") != proof[path/"freeze.json"]
            or done.get("expression_metrics") != proof[path/"review/expression-metrics.json"]
            or done.get("linkage_review") != proof[path/"review/linkage.html"]
            or freeze.get("protocol", {}).get("algorithm") != workflow._solver_signature()):
        raise ValueError(CHECK_ERROR)
    for name, expected in versions.items():
        run = store.version(root, name)/"run.json"
        if store.digest(run) != expected:
            raise ValueError(CHECK_ERROR)
        proof[run] = expected
    rows = _rows(root, path)
    if len(rows) != len(freeze["sources"]):
        raise ValueError(CHECK_ERROR)
    from . import link_score
    trial, metrics = link_score.evaluate(head, sol, rows, [r["kind"] for r in freeze["sources"]])
    if json.loads(json.dumps(metrics, allow_nan=False)) != store.load(path/"review/expression-metrics.json"):
        raise ValueError(CHECK_ERROR)
    sources = _sources(trial["views"], rows, "C")
    if not sources or any(freeze["sources"][s.view["index"]]["kind"] != "fresh" for s in sources):
        raise ValueError("这次检查没有可重演的新拍摄组机位")
    return sources


def _rank(source):
    row, v = source.row, source.view
    try:
        scale = sample.face_axes(row)[-1]
    except (ValueError, KeyError):
        return np.inf
    return abs(float(v.get("yaw", 0))) + min(33., 85./scale) + 11.*v.get("median_px", 0)/scale


def select(sources, anchor, views):
    if not sources:
        raise ValueError(BAD_ANCHOR)
    choices = {s.code: s for s in sources}
    if anchor is not None and anchor not in choices:
        raise ValueError(BAD_ANCHOR)
    if views and list(views) != ["all"]:
        if len(set(views)) != len(views) or set(views)-set(choices):
            raise ValueError(BAD_VIEWS)
        options = [choices[k] for k in views]
    else:
        options = sources
    anchors = [choices[anchor]] if anchor else sorted(options, key=_rank)
    return anchors, options


def frame(view, resolution):
    """A square crop at fixed model scale, preserving pixel centres and perspective."""
    K, R, t = [np.array(view[k], dtype=float) for k in ("K", "R", "t")]
    center = R @ np.array([0., .15, 2.1]) + t
    pixel = K @ center
    side = float(K[0, 0]*34.2/center[2])
    if not np.isfinite(side) or side <= 0 or center[2] <= 0:
        raise ValueError("外观机位无效")
    origin = pixel[:2]/pixel[2]+.5-side*.5
    K[:2, 2] += .5-origin
    K[:2] *= resolution/side
    K[:2, 2] -= .5
    return K.tolist(), [*origin.tolist(), side]


def focus(row, crop):
    """Only a few crop centres are needed for synchronized zoom, never dense face points."""
    xy = np.asarray(row.get("xy", []),float)
    if xy.ndim != 2 or xy.shape[0] < 468 or xy.shape[1] != 2:
        return {}
    center = {}
    for name, ids in [("eyes", [33,133,263,362]), ("mouth", [1,61,291,13,14]), ("hair", [10])]:
        mean = xy[ids].mean(0)
        if np.isfinite(mean).all():
            pt = (mean+.5-crop[:2])/crop[2]
            if name == "hair":
                pt[1] -= .026
            center[name] = np.round(np.clip(pt, .05, .95), 4).tolist()
    return center


def _posed(h, beta, v, linked=True):
    xyz = h.deform(beta, v["expression"]) + mimic.offset(h, v) + motion.offset(h, v)
    return xyz + linkage.offset(h, v) if linked else xyz


def _sample(source, model):
    sam, patch, valid = sample.measure(source.row, model)
    values = sample.profile(sam, patch, valid)
    if values["skin_n"] < 64 or not 28 < np.dot(values["face"], [.299, .587, .114]) < 252:
        raise ValueError("有效肤色样本不足，请改选清晰且光线均匀的外观参考")
    return sam, values


def _profile(folder, head, neutral, pos, ref, sam, values, style, part, stubble, lashes, beard):
    rgb, data, info = skin.pigment(head, pos, ref.view, sam, values)
    uv, gate = skin.mapping(head.V)
    hair = sample.choose_hair(values, style, part)
    guide, brow = sample.brow_sample(head, pos, neutral, ref.view, ref.row, sam)
    brow_source = "anchor"
    if guide is None:
        archived = workflow._archived_guide(folder)
        guide = archived["V"] if archived is not None and archived["V"].shape == (490, 3) else None
        brow_source = "archive" if guide is not None else "absent"
    iris, measured = sample.iris_color(sam)
    if lashes is None:
        width = sum(np.linalg.norm(sam.xy[a]-sam.xy[b]) for a,b in [(159,145),(386,374)])/(2.*sam.scale)
        lashes = float(.76+.36*sample.smooth(width, .54, 1.04)) if np.isfinite(width) else .89
    hair.update(edges=sample.hair_edges(sam), brow=brow, shave=stubble, lashes=lashes)
    meta = dict(hair=hair, color=info, iris=iris, iris_observed=measured, brow_source=brow_source,
                segmented=values["segmented"], measured=values, automatic=style == "auto",
                anchor=ref.code, anchor_yaw=float(ref.view.get("yaw", 0)))
    maps = dict(rgb=rgb, data=data, uv=uv, gate=gate, cavity=skin.cavity(head.V),
                grid=sample.scalp(neutral,head.F))
    choice = look_beard.choose(sam, values, meta["anchor_yaw"], beard, stubble)
    hair["beard"] = choice
    if choice["style"] not in ("none","stubble"):
        confidence = look_beard.support(head, pos, ref.view, sam, values)
        fields = look_whiskers.anchors(head.V, head.F, _LIP_BORDERS, confidence, choice["style"])
        for name,value in zip(("roots","bary","parts","limit"),fields,strict=True):
            maps["beard_"+name] = value
    return meta, maps, guide


def _alternate(ref, options):
    others = [s for s in options if s is not ref]
    if not others:
        return []
    def contrast(s):
        yaw = abs(s.view.get("yaw", 0)-ref.view.get("yaw", 0))
        action = np.abs(np.subtract(s.view["expression"], ref.view["expression"])).sum()
        return min(yaw, 39.) + float(action)*9.5 - max(0, yaw-45.)*.32
    return [max(others, key=contrast)]


def prepare(root, folder, output, model, *, anchor=None, views=None, check_id=None, style="auto",
            stubble=0., part=None, lashes=None, beard="auto", resolution=896, samples=32, device="auto"):
    head = load_head()
    beta = workflow._load_beta(folder, head)
    sol = store.load(folder/"solution.json")
    rows = _rows(root, folder)
    proof = {folder/"run.json": store.digest(folder/"run.json")}
    anchors, options = select(_sources(sol["views"], rows), anchor, views)
    h = manual.overlay(head, sol)
    neutral = h.deform(beta)
    for ref in anchors:
        if not np.isfinite(_rank(ref)):
            if ref is anchors[-1]:
                raise ValueError(BAD_ANCHOR)
            continue
        try:
            sam, values = _sample(ref, model)
            break
        except ValueError as exc:
            if ref is anchors[-1] or "摘要" in str(exc):
                raise
    group = [ref] + ([s for s in options if s is not ref] if views else _alternate(ref, options))
    if check_id is not None:
        group.extend(_checked(root, folder, check_id, head, sol, proof))
    originals = [s.row for s in group]
    workflow._check_sources(originals)
    info, maps, guide = _profile(folder, head, neutral, _posed(h, beta, ref.view), ref, sam, values,
                                 style, part, stubble, lashes, beard)
    maps.update(V=head.V, F=head.F, neutral=neutral, manual=np.zeros_like(neutral), dE=head.dE,
                eye_centers=head.eye_centers(beta), eye_radius=head.eye_radius)
    meta = dict(fingerprint=head.fingerprint, expression_names=head.expression_names, version=folder.name,
                lids=_LIDS, lips=_LIPS, borders=_LIP_BORDERS, samples=samples, resolution=resolution,
                device=device, views=[], **info)
    public = dict(schema="portrait-look-1", version=folder.name, run=proof[folder/"run.json"],
                  check_id=check_id, resolution=resolution, samples=samples, views=[], **info)
    for src in group:
        v, code, row = src.view, src.code, src.row
        state = scene._states(head, beta, [v], src.rows, neutral-head.deform(beta))[0]
        k, crop = frame(v, resolution)
        state.update(code=code, K=k, width=resolution, height=resolution)
        state.pop("weights")
        state.pop("used_ids")
        ref_url = review._reference(output, row)
        if not ref_url:
            raise ValueError("外观复核只读取本地原件")
        meta["views"].append(state)
        modes = ["clay", "skin", "full"]
        for key, active in [(code, True), ("base_"+code, False)]:
            if not active:
                if "linkage" not in state:
                    continue
                modes.append("base")
            pos = _posed(h, beta, v, linked=active)
            maps["pos_"+key] = pos
            brow = sample.brow_pose(head, neutral, pos, guide)
            if brow is not None:
                maps["brow_"+key] = brow
        guides = look_marks.traces(h, maps["pos_"+code], v, row, crop)
        if "base" in modes:
            guides["base"] = look_marks.traces(h, maps["pos_base_"+code], v, row, crop)["lines"]
        if src is ref:
            guides["hair"] = look_marks.hair_trace(sam, crop)
            guides["fringe_level"] = look_marks.central_fringe(sam)
        paths = {mode:f"{code}-{mode}.png" for mode in modes}
        if src is ref:
            paths.update(left=f"{code}-left.png", right=f"{code}-right.png")
        public["views"].append(dict(code=code, role="anchor" if src is ref else
                                    ("check" if code.startswith("C") else "fit"),
                                    source=ref_url, source_sha256=row["sha256"], crop=crop, focus=focus(row, crop),
                                    width=row["width"], height=row["height"], guides=guides,
                                    mirror=bool(row.get("transform",{}).get("mirror")),
                                    yaw=float(v.get("yaw", 0.)), images=paths))
    return meta, maps, public, originals, proof
