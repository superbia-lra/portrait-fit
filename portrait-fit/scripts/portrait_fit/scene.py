"""Stage a portable Blender project using only numeric head and camera state."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfileobj
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from .camera import project
from . import linkage, mimic, motion
from .observe import N_POINTS
from .store import digest


# +X is on the subject's left. The end views face inward in this order.
ANGLES = ((-90, "right-90", "右侧 90°"), (-45, "right-45", "右侧 45°"),
          (0, "front", "正面"), (45, "left-45", "左侧 45°"), (90, "left-90", "左侧 90°"))
TISSUE_REGIONS = ("arch", "orbital", "malar", "buccal", "chin_pad")


def _states(head, beta, views, rows, offset=None):
    out, seen = [], set()
    for view in views:
        i = view["index"]
        if not isinstance(i, (int, np.integer)) or not 0 <= i < len(rows) or i in seen:
            raise ValueError("视图必须对应唯一的有效观察序号")
        seen.add(i)
        row = rows[i]
        w, h = row["width"], row["height"]
        if min(w, h) < 4 or int(w) != w or int(h) != h:
            raise ValueError("无效的观察画幅")
        # Deliberate allowlist. Never visit file references, image bytes or raw measurements.
        mask = np.asarray(row.get("weights"))
        ids = np.asarray(view.get("used_ids"))
        if (mask.shape != (N_POINTS,) or mask.dtype.kind not in "biuf"
                or not np.isfinite(mask).all() or np.any((mask < 0) | (mask > 1))
                or ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
                or len(np.unique(ids)) != ids.size or not np.isin(ids, head.ids).all()
                or np.any(mask[ids] <= 0)):
            raise ValueError("无效的可见点遮罩")
        state = {k: np.asarray(view[k], float).tolist() for k in ("K", "R", "t", "expression")}
        gaze = view.get("gaze")
        gaze = np.asarray(gaze if gaze is not None else [[0., 0., 1.]] * 2)
        if (gaze.shape != (2, 3) or gaze.dtype.kind not in "iuf" or not np.isfinite(gaze).all()
                or not np.allclose(np.linalg.norm(gaze, axis=1), 1., rtol=0., atol=1.e-6)):
            raise ValueError("每个机位的视线须为两个模型坐标系单位向量")
        state["gaze"] = gaze.astype(float).tolist()
        vertices = head.deform(beta, state["expression"])
        if offset is not None:
            vertices += offset
        for key, schema, decode in (("pose", "view-1", mimic.offset), ("motion", "motion-1", motion.offset)):
            if view.get(key) is None:
                continue
            action = decode(head, view)
            # Action vertices and visible image landmarks use different indices.
            vertex_ids = np.flatnonzero(np.any(action != 0., axis=1))
            if vertex_ids.size:
                vertices += action
                state[key] = dict(schema=schema, topology=head.fingerprint,
                                  indices=vertex_ids.tolist(), offsets=action[vertex_ids].tolist())
        fields = linkage.components(head, view)
        if fields:
            # Only model-space offsets belong in the portable snapshot.
            state["linkage"] = linkage.pack(head, fields)
            for delta in fields.values():
                vertices += delta
        project(vertices, state["K"], state["R"], state["t"])
        out.append(dict(index=int(i), width=int(w), height=int(h),
                        weights=mask.tolist(), used_ids=ids.tolist(), **state))
    if not out:
        raise ValueError("缺少有效机位")
    return out


def _regional_fields(head, layers, fields, prefix):
    if fields is None:
        return []
    if not isinstance(fields, dict) or not set(fields).issubset(TISSUE_REGIONS):
        raise ValueError(f"无效的软组织分区 {prefix}")
    regions = [area for area in TISSUE_REGIONS if area in fields]
    for area in regions:
        field = np.asarray(fields[area])
        if (field.shape != head.V.shape or field.dtype.kind not in "iuf"
                or not np.isfinite(field).all()):
            raise ValueError(f"软组织分区顶点数量或数值无效 {prefix}_{area}")
        layers[prefix + "_" + area] = field.astype(float, copy=False)
    return regions


def _archive(path, head, beta, views, rows, run_id, resolution, manual=None,
             detail=None, likeness=False, tone=None, parts=None, *, tissue=None, sculpt=None,
             fixed_brows=False):
    for name in ("geometry.npz", "scene.json"):
        target = path / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"保留已有文件 {name}")
    if not isinstance(likeness, bool) or not isinstance(fixed_brows, bool):
        raise ValueError("眉形模式须为布尔值")
    edited = manual is not None
    manual = np.asarray(manual,float) if edited else np.zeros_like(head.V)
    if manual.shape!=head.V.shape or not np.isfinite(manual).all():
        raise ValueError("手改层顶点数量或数值不符合头模")
    neutral = head.deform(beta)
    layers = {}
    tissue_regions = _regional_fields(head, layers, tissue, "tissue")
    # The signed volume brushes start at zero and never alter the fitted surface.
    sculpt_regions = _regional_fields(head, layers, sculpt, "sculpt")
    if tone is not None:
        tone=np.asarray(tone,float)
        if (not likeness or tone.shape!=(len(head.V),) or not np.isfinite(tone).all()
                or tone.min()<.2 or tone.max()>1.):
            raise ValueError("五官明暗层格式不相容")
        layers["tone"]=tone
    if detail is not None:
        detail = np.asarray(detail)
        if (detail.shape != head.V.shape or detail.dtype.kind not in "iuf"
                or not np.isfinite(detail).all()):
            raise ValueError("精修层顶点数量或数值不符合头模")
        layers["detail"] = detail.astype(float, copy=False)
        neutral += layers["detail"]
        # An Edit captured from a tissue slider is relative to the full fit.
        # Test it only after adding back the original tissue fields.
        if (any(head.surface_issues(neutral).values()) or
                (edited and not tissue_regions and any(head.surface_issues(neutral + manual).values()))):
            raise ValueError("精修后的中性头模出现翻面、眼睑塌陷或唇缘反转")
    if parts:
        if detail is None or not set(parts)<={"eyes","nose","lips","chin","jaw"}:
            raise ValueError("无效的精修分区")
        for area,field in parts.items():
            field=np.asarray(field,float)
            if field.shape!=head.V.shape or not np.isfinite(field).all():
                raise ValueError("精修分区顶点数量或数值无效")
            layers["local_"+area]=field
        if not np.allclose(sum(layers["local_"+a] for a in parts),detail,atol=1.e-9,rtol=0.):
            raise ValueError("自动精修分区与整体修形不符")
    offset = manual + layers.get("detail", 0.)
    if tissue_regions:
        tissue_total = sum(layers["tissue_" + area] for area in tissue_regions)
        neutral += tissue_total
        offset += tissue_total
        if (not np.isfinite(neutral).all() or any(head.surface_issues(neutral).values()) or
                (edited and any(head.surface_issues(neutral + manual).values()))):
            raise ValueError("软组织修形后的中性头模出现翻面、眼睑塌陷或唇缘反转")
    states = _states(head, beta, views, rows, offset)
    changed = np.where(np.any(manual!=0., axis=1))[0].tolist()
    brows = path / "brows.npz"
    # In a frozen comparison the absence of a guide is also inherited.
    if (not fixed_brows and not brows.exists()
            and all("yaw" in v and "xy" in rows[v["index"]] for v in views)):
        from . import appearance
        make_guide = appearance.brows if likeness else appearance.old_brows
        guide = make_guide(replace(head, V=head.V + offset), beta, views, rows)
        if guide is not None:
            path.mkdir(exist_ok=True)
            with brows.open("xb") as fp:
                np.savez_compressed(fp, V=guide["V"], F=guide["F"], views=guide["views"])
    if brows.exists():
        with np.load(brows, allow_pickle=False) as source:
            v, f = source["V"], source["F"]
            if (v.ndim != 2 or v.shape[1] != 3 or v.dtype.kind not in "fiu"
                    or not np.isfinite(v).all() or f.ndim != 2 or f.shape[1] != 3
                    or f.dtype.kind not in "iu" or not f.size or f.min() < 0 or f.max() >= len(v)):
                raise ValueError("眉部网格需要有效的三角面")
            if likeness:
                from . import accents
                if "shade" in source:
                    shade=source["shade"]
                    if (shade.shape!=(len(v),) or shade.dtype.kind!="f" or not np.isfinite(shade).all()
                            or shade.min()<.20 or shade.max()>1.):
                        raise ValueError("眉部明暗层格式不相容")
                    layers["arch_shade"]=shade
                # Match the reference surface used in the 0.2 / 0.3 review.
                brow_offset = layers.get("detail", 0.) if fixed_brows else offset
                actual = replace(head, V=head.V + brow_offset)
                for entry in states:
                    guide=accents.follow(actual,beta,entry,dict(V=v,F=f))
                    if guide is not None:
                        layers["brow_"+str(entry["index"])]=guide["V"]
    path.mkdir(exist_ok=True)
    geometry = path / "geometry.npz"
    fields = ("V", "F", "dV", "dE", "eyes", "d_eyes", "eye_radius", "ids", "tri", "bary", "confidence")
    with geometry.open("xb") as fp:
        np.savez_compressed(fp, **{name: getattr(head, name) for name in fields},
                            beta=np.asarray(beta, float), neutral=neutral,
                            eye_centers=head.eye_centers(beta), manual=manual, **layers)
    meta = dict(schema=1, run_id=run_id, fingerprint=head.fingerprint,
                geometry_sha256=digest(geometry), brows_sha256=digest(brows) if brows.exists() else None,
                units="model cm", blender_axes=["x", "-z", "y"],
                roles=head.roles.tolist(), shape_names=head.shape_names,
                expression_names=head.expression_names, locked_regions=["manual"] if edited else [],
                manual_relative_to="neutral", manual_mask=changed if edited else None,
                has_detail=detail is not None, likeness=likeness,
                view_frame="full corrected image, top-left pixel center", gaze="per_view",
                views=states, resolution=resolution, angles=ANGLES)
    if tissue_regions:
        meta["tissue_regions"] = tissue_regions
    if sculpt_regions:
        meta["sculpt_regions"] = sculpt_regions
    encoded = json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
    with (path / "scene.json").open("xb") as fp:
        fp.write(encoded)
    # Bind both processes and publication to the exact manifest written here.
    return sha256(encoded).hexdigest(), meta


def _check_inputs(data, scene_hash, manifest):
    for name, expected in (("scene.json", scene_hash), ("geometry.npz", manifest["geometry_sha256"]),
                           ("brows.npz", manifest["brows_sha256"])):
        path = data / name
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"建场输入被重定向，暂停发布。{name}")
        if expected is None:
            valid = not path.exists()
        else:
            valid = path.is_file() and digest(path) == expected
        if not valid:
            raise ValueError(f"建场输入在渲染期间发生变化，暂停发布。{name}")


def _check_linkage_proof(manifest, proof):
    """Require a cold-open reset check for each linked photo before publishing."""
    expected = [(view["index"], list(view.get("linkage", {}).get("parts", {})))
                for view in manifest["views"]]
    count = sum(bool(parts) for _, parts in expected)
    if not count:
        return
    regions = [area for area in linkage.REGIONS if any(area in parts for _, parts in expected)]
    sequence = proof.get("sequence", [])
    if (proof.get("linkage_snapshots") != count or proof.get("linkage_controls") != regions
            or proof.get("linkage_reset_roundtrip") is not True
            or not isinstance(sequence, list) or len(sequence) != len(expected) + 2
            or not all(isinstance(record, dict) for record in sequence)
            or sequence[0] != sequence[-2] or sequence[-1].get("index") is not None):
        raise ValueError("逐照联动缺少完整的重开和归零验证")
    for (index, parts), record in zip(expected, sequence[:-2], strict=True):
        if (record.get("index") != index or record.get("view_linkage") is not bool(parts)
                or record.get("linkage_controls") != parts
                or record.get("linkage_combinations") != (2 ** len(parts) if parts else 0)):
            raise ValueError("逐照联动的重开验证与分区不符")


def _run(blender, step, data, work, run_id, fingerprint, deadline):
    script = Path(__file__).with_name("blender_scene.py").resolve()
    command = [str(blender), "--background", "--factory-startup", "--disable-autoexec",
               "--python-exit-code", "1", "--python", str(script), "--",
               step, str(data), str(work), run_id, fingerprint]
    try:
        result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                                timeout=max(.01, deadline - monotonic()))
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"Blender {step} 超时") from exc
    if result.returncode:
        raise RuntimeError(f"Blender {step} 失败 ({result.returncode})\n"
                           + (result.stdout + result.stderr)[-1750:])


def stage_scene(folder, head, beta, views, rows, run_id, blender, *, resolution=800, timeout=600,
                manual=None, detail=None, likeness=False, tone=None, parts=None, tissue=None, sculpt=None,
                fixed_brows=False):
    """Build, cold-open and render a new version. Never open an existing .blend."""
    folder = Path(folder).resolve()
    data = folder / "scene-data"
    pngs = [f"review/neutral/{name}.png" for _, name, _ in ANGLES]
    outputs = ["head.blend", *pngs, "reopen.json"]
    for name in [*outputs, "scene-data/scene.json", "scene-data/geometry.npz", "scene-data/brows.npz"]:
        target = folder / name
        if target.resolve() != target or target.is_symlink():
            raise ValueError("建场目录不能包含重定向链接")
        if name != "scene-data/brows.npz" and target.exists():
            raise FileExistsError(f"保留已有文件 {name}")
    if not isinstance(resolution, int) or not 4 <= resolution <= 65536:
        raise ValueError("无效的中性图分辨率")
    if not isinstance(run_id, str) or not run_id or not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("缺少有效的运行编号或时间预算")
    run = folder / "run.json"
    if run.exists() and json.loads(run.read_text(encoding="utf-8-sig")).get("run_id") != run_id:
        raise ValueError("建场运行编号与工程版本不符")
    deadline = monotonic() + timeout
    scene_hash, manifest = _archive(data, head, beta, views, rows, run_id, resolution,
                                    manual, detail, likeness, tone, parts, tissue=tissue, sculpt=sculpt,
                                    fixed_brows=fixed_brows)
    if not blender or not Path(blender).is_file():
        raise FileNotFoundError("缺少 Blender 可执行文件，已保留建场数值文件")
    with TemporaryDirectory(dir=folder, prefix=".stage-") as tmp:
        work = Path(tmp)
        _run(blender, "build", data, work, run_id, scene_hash, deadline)
        blend_hash = digest(work / "head.blend")
        _run(blender, "reopen", data, work, run_id, blend_hash, deadline)
        proof = json.loads((work / "reopen.json").read_text(encoding="utf-8"))
        if (proof.get("ok") is not True or proof.get("run_id") != run_id
                or proof.get("scene_sha256") != scene_hash
                or any(proof.get("renders", {}).get(Path(name).stem) != digest(work / name) for name in pngs)
                or proof.get("blend_sha256") != blend_hash or digest(work / "head.blend") != blend_hash):
            raise ValueError("场景重开证据与本轮建场不符")
        _check_inputs(data, scene_hash, manifest)
        _check_linkage_proof(manifest, proof)
        for name in outputs:
            destination = folder / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with (work / name).open("rb") as src, destination.open("xb") as dst:
                copyfileobj(src, dst)
    return [dict(label=label, path=f"neutral/{name}.png") for _, name, label in ANGLES]
