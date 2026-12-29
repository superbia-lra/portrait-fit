"""Project operations. All solver calls are local, and new work uses a new directory."""
from copy import deepcopy
from dataclasses import replace
from time import monotonic
from hashlib import sha256
import os
from pathlib import Path
import platform
from importlib.metadata import PackageNotFoundError, version as package_version

import numpy as np

from . import accents, detail, gaze, mimic, motion, soft, store
from .appearance import brows, old_brows
from .evidence import ALIGN_ROLES, CHECK_ROLES, SCORING_VERSION
from .fit import FOCAL_SCALES, align
from .strategy import MACRO, choose
from .head import load_head
from .manual import displacement, overlay
from .review import write_review


def _solver_signature():
    h=sha256()
    for name in ("head", "observe", "image_io", "camera", "surface", "fit", "numerical", "evidence", "overlap", "strategy", "manual",
                 "detail", "detail_guard", "gaze", "appearance", "mimic", "jaw", "accents",
                 "soft", "arch", "motion", "lip_seam", "tissue_basis", "tissue_fit", "tissue_guard",
                 "tissue_sources", "workflow"):
        h.update(Path(__file__).with_name(f"{name}.py").read_text(encoding="utf8").encode())
    # Missing optional 0.4 files must invalidate a prior checkpoint while the
    # explicit legacy modes and neutral-only checks stay usable.
    extra = [Path(__file__).with_name(f"{name}.py")
             for name in ("linkage", "link_basis", "link_guard", "link_prior", "link_solver", "link_score",
                          "link_calibration", "link_curve", "link_skin", "link_aperture")]
    extra.append(Path(__file__).resolve().parents[2]/"assets"/"face_units_v1.npz")
    for path in extra:
        h.update(path.name.encode())
        try:
            data = path.read_bytes() if path.suffix == ".npz" else path.read_text(encoding="utf8").encode()
        except FileNotFoundError:
            h.update(b"absent")
        else:
            h.update(sha256(data).digest())
    return h.hexdigest()


def versions():
    out = {"python":platform.python_version()}
    for package in ("numpy", "scipy", "opencv-contrib-python","mediapipe","pillow","threadpoolctl"):
        try:
            out[package] = package_version(package)
        except PackageNotFoundError:
            out[package] = "missing"
    return out


def _local(root, rows):
    """Preserve the link on the same drive. Other Windows drives need absolute paths."""
    out = deepcopy(rows)
    for row in out:
        for key in ("path","duplicate_of"):
            if not row.get(key):
                continue
            p = Path(row[key]).resolve()
            try:
                row[key] = Path(os.path.relpath(p,root)).as_posix()
            except ValueError:
                row[key] = p.as_posix()
    return out


def _restore(root, rows):
    out = deepcopy(rows)
    for row in out:
        for key in ("path","duplicate_of"):
            if row.get(key):
                row[key] = str((root / row[key]).resolve())
    return out


def _valid_input(rows):
    if not rows or not any(r.get("status")=="ok" for r in rows):
        raise ValueError("没有可用面部测点，请检查清晰度、多人目标或侧面稀疏标注")


def _check_sources(rows, *, missing_allowed=False):
    for r in rows:
        if r.get("status") != "ok":
            continue
        path = Path(r["path"])
        if missing_allowed and not path.exists():
            continue
        if not path.is_file() or not r.get("sha256") or store.digest(path) != r["sha256"]:
            raise ValueError(f"原图已变更或缺失，拒绝按同名替代。{path.name}")


def _linkage_fields(head, result):
    """Order the independent snapshot keys without baking any into the neutral."""
    views = result.get("views", ())
    if "linkage" not in result:
        if any("linkage" in v for v in views):
            raise ValueError("模型参数与落盘网格不符")
        return {}
    if "tissue" not in result or "detail" not in result:
        raise ValueError("模型参数与落盘网格不符")
    from . import linkage
    linkage.validate(head, result)
    fields = np.zeros((len(views), len(linkage.REGIONS), *head.V.shape), float)
    for i, view in enumerate(views):
        parts = linkage.components(head, view)
        for j, region in enumerate(linkage.REGIONS):
            if region in parts:
                fields[i, j] = parts[region]
    return {"linkage_cm": fields}


def _persist_solution(folder, head, result):
    views = result["views"]
    delta = displacement(head,result)
    fine = detail.offset(head,result)
    surface = soft.offset(head,result)
    extra = _linkage_fields(head, result)
    if "tissue" in result:
        extra.update(tissue_cm=surface,
                     motion_cm=np.array([motion.offset(head,v) for v in views]),
                     pose_cm=np.array([mimic.offset(head,v) for v in views]))
    store.save(folder/"solution.json",result)
    np.savez_compressed(folder/"fit.npz",
        beta=np.asarray(result["beta"],float), fingerprint=np.asarray(head.fingerprint),
        model_cm=head.deform(result["beta"])+fine+surface+delta, manual=delta, detail_cm=fine, **extra,
        original_indices=np.array([v["index"] for v in views]),
        **{key: np.asarray([v[key] for v in views],float) for key in ("K","R","t","expression")})


def _load_beta(folder,head):
    with np.load(folder/"fit.npz",allow_pickle=False) as params:
        if str(params["fingerprint"]) != head.fingerprint:
            raise ValueError("通用头模版本、映射或形变场不相容")
        beta = params["beta"].copy()
        solution = store.load(folder/"solution.json")
        delta = displacement(head,solution)
        fine = detail.offset(head,solution)
        surface = soft.offset(head,solution)
        bad = "模型参数与落盘网格不符"
        if ("linkage" in solution) != ("linkage_cm" in params.files):
            raise ValueError(bad)
        linked = _linkage_fields(head, solution)
        if "tissue" in solution:
            views = solution["views"]
            expected = dict(linked, tissue_cm=surface, manual=delta,
                            motion_cm=np.array([motion.offset(head,v) for v in views]),
                            pose_cm=np.array([mimic.offset(head,v) for v in views]),
                            original_indices=np.array([v["index"] for v in views]),
                            **{key:np.asarray([v[key] for v in views],float)
                               for key in ("K","R","t","expression")})
            if ("detail" not in solution
                    or any(k not in params or not np.array_equal(value,params[k])
                           for k,value in expected.items())):
                raise ValueError(bad)
        elif ({"tissue_cm","motion_cm","pose_cm"}.intersection(params.files)
              or any("motion" in v for v in solution.get("views",()))):
            raise ValueError(bad)
        if (not np.array_equal(beta,solution["beta"]) or
                ("detail" in solution and "detail_cm" not in params) or
                ("detail_cm" in params and not np.array_equal(fine,params["detail_cm"])) or
                ("manual" in params and not np.array_equal(delta,params["manual"])) or
                not np.allclose(head.deform(beta)+fine+surface+delta,params["model_cm"],rtol=0.,atol=1.e-6)):
            raise ValueError("模型参数与落盘网格不符")
    return beta


def _check_expression_base(source, candidate):
    """Removing the new keys must recover every field in the original 0.3 solution."""
    previous = {k: value for k, value in candidate.items() if k != "linkage"}
    previous["views"] = [{k: value for k, value in view.items() if k != "linkage"}
                         for view in candidate["views"]]
    if "linkage" not in candidate or previous != source:
        raise ValueError("表情候选与原软组织版本不一致")


def _archived_guide(folder):
    """Use only the brow guide recorded with the selected, verified version."""
    key = "scene-data/brows.npz"
    expected = store.load(folder/"run.json")["hashes"].get(key)
    if expected is None:
        return None
    path = store._inside(folder, key)
    if path != folder/key or store.digest(path) != expected:
        raise ValueError("眉形存档已改变或丢失，保留原件")
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def _opening_ratio(row, view):
    """Classify only complete detector arcs, independently of fit residuals."""
    from . import link_aperture, lip_seam
    inside = np.asarray((lip_seam.UPPER, lip_seam.LOWER))
    outside = np.asarray(((37, 0, 267), (84, 17, 314)))
    required = {61, 291, 78, 308, 13, 14, *outside.ravel()}
    try:
        if (not abs(view["yaw"]) <= 25. or not required <= set(view["used_ids"])
                or row.get("option", {}).get("sparse")):
            return None
        xy = link_aperture._pixels(row, np.r_[inside.ravel(), outside.ravel(), 61, 291])
        if xy is None or not np.array_equal(xy, row.get("raw_xy")):
            return None
        # In the 78 -> 308 frame, y is signed normal distance / lip width.
        ends = xy[[78, 308]]
        uv, width = lip_seam._relative(xy[inside], ends)
        corners, _ = lip_seam._relative(xy[[61, 291]], ends)
        rim, _ = lip_seam._relative(xy[outside], ends)
        gap = uv[1, :, 1] - uv[0, :, 1]
        if (width < 52. or not -.15 < corners[0, 0] < 0. or not 1. < corners[1, 0] < 1.15
                or max(abs(corners[:, 1])) > .12 or np.min(np.diff(uv[:, :, 0], axis=1)) < .011
                or np.max(abs(uv[0, :, 0] - uv[1, :, 0])) > .12
                or np.max(abs(uv[:, :, 1])) > .47 or np.min(gap) < -.01
                or np.max(abs(np.diff(uv[:, 1:-1, 1], n=2, axis=1))) > .092
                or np.max(abs(np.diff(gap[1:-1], n=2))) > .105):
            return None
        for line, outer, sign in zip(uv, rim, (-1., 1.), strict=True):
            x = outer[:, 0]
            if (not 0. < x[0] < x[1] < x[2] < 1. or not .25 < x[1] < .75
                    or min(sign * (outer[:, 1] - np.interp(x, line[:, 0], line[:, 1]))) < .01):
                return None
        center = float(gap[5])  # 13 -> 14
        if np.max(gap) <= .33:
            return center
        # A single separated pair, a one-sided opening and a merely moderate
        # opening are all inconclusive. Require support all the way to both ends.
        sides = np.array([gap[1:6], gap[9:4:-1]])
        if (.45 <= center <= .80 and np.min(np.diff(sides, axis=1)) >= -.04
                and np.all(sides[:, :4] >= center * np.array([.18, .42, .65, .78]))):
            return center
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, FloatingPointError):
        pass
    return None


def _only_expression_limits(result):
    """Require all three joint starts and the independent macro start to agree."""
    if result.get("method") != "failed" or result.get("views") or result.get("beta") is not None:
        return False
    for fit, scales in ((result, FOCAL_SCALES), (result.get("coarse", {}), (1.4,))):
        diagnostics = fit.get("diagnostics", {})
        branches = diagnostics.get("branches", ())
        if (fit.get("converged") is not False or diagnostics.get("reason") != "no_converged_branch"
                or tuple(b.get("focal_scale") for b in branches) != scales
                or any(b.get("converged") is not False or b.get("reason") != "repeated_expression_boundary"
                       for b in branches)):
            return False
    return True


def _opening_retry_valid(head, trial, keep):
    if (trial.get("method") != "joint" or trial.get("converged") is not True
            or trial.get("beta") is None or trial["diagnostics"].get("reason") != "stable"
            or not any(b.get("converged") for b in trial["diagnostics"].get("branches", ()))):
        return False
    # Never reactivate a duplicate, renumber a camera, or let a secondary
    # comparison use the very observation that caused the failure.
    for key in ("views", "base_views"):
        if [v["index"] for v in trial[key]] != keep:
            return False
        if any(v["index"] not in keep for v in trial.get("coarse", {}).get(key, ())):
            return False
    try:
        for pose in [None, *(v["expression"] for v in trial["views"])]:
            if any(head.surface_issues(head.deform(trial["beta"], pose)).values()):
                return False
    except (ValueError, TypeError, FloatingPointError):
        return False
    return True


def _choose_new(rows, head, timeout):
    """At most one whole-batch retry within the original fit budget."""
    deadline = monotonic() + timeout
    first = choose(rows, head=head, timeout=timeout)
    if not _only_expression_limits(first) or monotonic() >= deadline:
        return first, rows
    openings = {}
    regular = 0
    for view in first["base_views"]:
        i = view["index"]
        ratio = _opening_ratio(rows[i], view)
        if ratio is not None:
            if ratio >= .45:
                openings[i] = ratio
            else:
                regular += 1
    if not openings or regular < 2:
        return first, rows
    keep = [v["index"] for v in first["base_views"] if v["index"] not in openings]
    # No pixels, hashes or detector samples from a rejected image may reach
    # the retry or the later source-group, sculpting and expression passes.
    filtered = [dict(status="skip", reason="extreme_opening", path=r["path"]) if i in openings else r
                for i, r in enumerate(rows)]
    remaining = deadline - monotonic()
    if remaining <= 0:
        return first, rows
    report = dict(excluded=[dict(index=i, reason="extreme_opening", opening_ratio=gap)
                            for i, gap in openings.items()], timeout_seconds=remaining,
                  initial=first["diagnostics"], initial_macro=first["coarse"]["diagnostics"])
    try:
        trial = choose(filtered, head=head, timeout=remaining)
        accepted = _opening_retry_valid(head, trial, keep)
        if monotonic() >= deadline:
            report["status"] = "time_budget"
        elif accepted:
            report["status"] = "accepted"
            return dict(trial, diagnostics=dict(trial["diagnostics"], opening_retry=report)), filtered
        else:
            report.update(status="rejected", retry=trial["diagnostics"])
    except TimeoutError:
        report["status"] = "time_budget"
    return dict(first, diagnostics=dict(first["diagnostics"], opening_retry=report)), rows


def _publish(root, rows, blender, parent, *, scene_fn=None, old_fit=None, resumed_from=None,
             resolution=800, timeout=180., credit=None, precheck=None, recommend=False, head=None,
             classic=False, operation=None, only=None, v02=False, v03=False):
    if sum(map(bool, (classic, v02, v03))) > 1:
        raise ValueError("不能同时指定两个基础版本")
    if operation is None:
        operation = ("capture" if old_fit is not None and old_fit.get("method")=="manual"
                     else ("revise" if parent else "new"))
    if head is None:
        head=load_head()
    folder=store.begin(root,parent)
    try:
        stored = _local(root,rows)
        store.save(folder/"observations.json",stored)
        run = store.checkpoint(folder,"observed",["observations.json"],
                         solver=_solver_signature(),fingerprint=head.fingerprint,environment=versions(),
                         resumed_from=resumed_from,precheck=precheck,credit=credit,
                         operation=operation,classic=classic,only=only,v02=v02,v03=v03,
                         parent_run_sha256=store.state(root)["versions"].get(parent),
                         timeout=timeout,resolution=resolution,requested_recommendation=recommend)
        if not (root/"inputs"/"manifest.json").exists():
            keys=("path","sha256","pixel_hash","option","status","reason","group")
            store.save(root/"inputs"/"manifest.json",[{k:r.get(k) for k in keys} for r in stored])
        if old_fit is not None:
            result = old_fit
        elif (operation == "new" and parent is None and resumed_from is None and only is None
              and not (classic or v02 or v03)):
            result, rows = _choose_new(rows, head, timeout)
        else:
            result = choose(rows, head=head, timeout=timeout)
        if not result.get("converged") or result.get("beta") is None or not result["views"]:
            store.save(folder/"diagnostics.json",result["diagnostics"])
            raise ValueError("没有可靠的收敛解，已保留诊断。"+result["diagnostics"].get("reason",""))
        # Only a new broad fit or a deliberate refinement enters this pass.
        if (not classic and result.get("method")=="joint" and "detail" not in result
                and (old_fit is None or operation=="refine")):
            result=deepcopy(result)
            result["detail"] = detail.compute(head,rows,result["beta"],result["views"],only=only)
            contrast,profile=accents.study(rows,result["views"])
            result["detail"].update(contrast=contrast,brow_profile=profile)
            refined=overlay(head,result)
            for v in result["views"]:
                row=rows[v["index"]]
                pose=mimic.estimate(refined,result["beta"],v,row)
                if pose is not None:
                    v["pose"]=pose
                axes=gaze.estimate(refined,result["beta"],v,row)
                if axes is not None and pose is not None:
                    posed=replace(refined,V=refined.V+mimic.offset(refined,v))
                    axes=gaze.estimate(posed,result["beta"],v,row)
                if axes is not None:
                    v["gaze"]=axes
        if (not classic and not v02 and only is None and result.get("method")=="joint"
                and "detail" in result and "tissue" not in result
                and (old_fit is None or operation in ("refine","tissue"))):
            result=deepcopy(result)
            previous=overlay(head,result)
            result["tissue"]=soft.compute(previous,rows,result["beta"],result["views"])
            provisional=overlay(head,result)
            for v in result["views"]:
                if result["tissue"]["skipped"].get(str(v["index"]))=="source_conflict":
                    continue
                extra=soft.pose(provisional,result["beta"],v,rows[v["index"]])
                if extra is not None:
                    v["motion"]=extra
        if (operation in ("new", "revise", "expression") and not (classic or v02 or v03)
                and only is None and result.get("method") == "joint" and "tissue" in result
                and "linkage" not in result):
            from . import linkage
            # Keep the baseline and the working views independent even when they
            # initially shared a list. An interrupted solve has no partial fit.
            candidate = deepcopy({k: value for k, value in result.items() if k != "views"})
            candidate["views"] = deepcopy(result["views"])
            linkage.apply(head, rows, candidate)
            _check_expression_base(result, candidate)
            result = candidate
        _persist_solution(folder,head,result)
        store.checkpoint(folder,"fit",["fit.npz","solution.json"],method=result["method"],
                         tissue_schema=result.get("tissue",{}).get("schema"),
                         linkage_schema=result.get("linkage",{}).get("schema"))
        actual = overlay(head,result)
        layers = {}
        if result["method"]=="manual":
            layers["manual"]=displacement(head,result)
        if "detail" in result:
            layers["likeness"]=True
            if result["detail"].get("contrast"):
                layers["tone"]=accents.mask(head,result["detail"]["contrast"])
            if result["detail"]["applied"]:
                layers["detail"]=detail.offset(head,result)
                if result.get("method")!="manual":
                    layers["parts"]=detail.components(head,result)
        prior=actual
        if "tissue" in result:
            layers["tissue"]=soft.components(head,result)
            if result["method"]!="manual":
                prior=overlay(head,{k:v for k,v in result.items() if k!="tissue"})
                layers["sculpt"]=soft.brushes(actual,result["beta"])
                layers["fixed_brows"]=True
        if operation in ("tissue", "expression"):
            # The guide belongs to the old fit. Re-estimating it on the new
            # surface would defeat the isolation of the visual A/B comparison.
            guide = _archived_guide(store.version(root, parent))
        else:
            brow_args=(prior,result["beta"],result["views"],rows)
            guide=(brows(*brow_args,profile=result["detail"].get("brow_profile"))
                   if "detail" in result else old_brows(*brow_args))
        if guide is not None:
            (folder/"scene-data").mkdir(exist_ok=True)
            np.savez_compressed(folder/"scene-data"/"brows.npz", **guide)
        if scene_fn is None:
            from .scene import stage_scene
            scene_fn = stage_scene
        neutral = scene_fn(folder,head,result["beta"],result["views"],rows,run["run_id"],
                           blender,resolution=resolution,**layers)
        scene_files = [str(f.relative_to(folder)) for f in (folder/"scene-data").rglob("*") if f.is_file()]
        if not scene_files:
            raise ValueError("缺少建场数值文件")
        store.checkpoint(folder,"scene",["head.blend","reopen.json",*scene_files],
                         brow_archive=guide is not None)
        metrics = write_review(folder/"review",folder.name+" · 中性头模",rows,result["beta"],
                               result["views"],np.zeros(len(head.dV)),result["base_views"],
                               head=actual,reference_head=head,neutral=neutral,skipped=result["skipped"],
                               credit=credit,guide=guide,detail=result.get("detail"),
                               tissue=result.get("tissue"),before_tissue=prior,
                               before_detail=replace(head,V=head.V+layers["manual"]) if "manual" in layers else head,
                               coarse=result.get("coarse"), method=result["method"])
        if len(metrics["views"]) != len(result["views"]):
            raise ValueError("同机位复核图与有效拟合图数量不一致")
        if "linkage" in result:
            from . import link_review
            link_review.write(folder/"review", head, result, rows, credit=credit, guide=guide)
            if not (folder/"review"/"linkage.html").is_file():
                raise ValueError("缺少本轮表情联动对照页")
        review_files=[str(f.relative_to(folder)) for f in (folder/"review").rglob("*") if f.is_file()]
        store.checkpoint(folder,"review",review_files,valid_views=len(metrics["views"]),
                         skipped_count=len(metrics["skipped"]),coverage=metrics["coverage"])
        store.finish(folder,recommend=recommend)
        return folder
    except Exception as exc:
        record=store.load(folder/"run.json")
        if record["status"] != "ready":
            record.update(status="incomplete",error=type(exc).__name__,error_note=str(exc)[:500])
            store.save(folder/"run.json",record)
        raise


def build(root, rows, blender, **options):
    root=Path(root).resolve()
    _valid_input(rows)
    _check_sources(rows)
    head=load_head()
    store.initialize(root)
    return _publish(root,rows,blender,None,head=head,recommend=True,**options)


def _refine_source(root,base,only=None):
    solution=store.load(base/"solution.json")
    if store.state(root).get("locked_regions") or solution.get("method")=="manual":
        raise ValueError("存在手改或锁定区域，当前求解器不支持跨版自动合并修形")
    if only is not None and (not only or not set(only)<=set(detail.ZONES)):
        raise ValueError("无效的精修部位")
    if "detail" in solution and only is None:
        raise ValueError("这个版本已经做过自动精修，请使用原始版本或明确补照修订")
    if solution.get("method")!="joint":
        raise ValueError("大形降级版本缺少稳定的局部结构，请先补照修订再精修")
    _load_beta(base,load_head())
    solution.pop("detail",None)
    solution.pop("tissue",None)
    solution.pop("linkage",None)
    for v in solution["views"]:
        v.pop("linkage",None)
        v.pop("motion",None)
        v.pop("gaze",None)
        v.pop("pose",None)
    return solution


def _tissue_source(root,base):
    solution=store.load(base/"solution.json")
    if store.state(root).get("locked_regions") or solution.get("method")=="manual":
        raise ValueError("存在手改或锁定区域，当前求解器不支持跨版自动合并修形")
    if "tissue" in solution:
        raise ValueError("当前版本已有软组织层，请勿重复叠加")
    if solution.get("method")!="joint" or "detail" not in solution:
        raise ValueError("请从联合拟合的精修版本添加软组织层")
    _load_beta(base,load_head())
    return solution


def tissue(root, blender, *, version=None, scene_fn=None, resolution=None, timeout=180.):
    """Branch an existing 0.2 head without rerunning the calibrated first stages."""
    root=Path(root).resolve()
    base=store.version(root,version)
    result=_tissue_source(root,base)
    run=store.load(base/"run.json")
    rows=_restore(root,store.load(base/"observations.json"))
    _valid_input(rows)
    _check_sources(rows,missing_allowed=True)
    return _publish(root,rows,blender,base.name,old_fit=result,operation="tissue",scene_fn=scene_fn,
                    resolution=resolution or run["resolution"],timeout=timeout,
                    credit=run.get("credit"),recommend=False)


def _expression_source(root, base):
    result = store.load(base/"solution.json")
    if store.state(root).get("locked_regions") or result.get("method") == "manual":
        raise ValueError("存在手改或锁定区域，当前求解器不支持跨版自动合并修形")
    if "linkage" in result:
        raise ValueError("当前版本已有表情联动层，请勿重复叠加")
    if result.get("method") != "joint" or "detail" not in result or "tissue" not in result:
        raise ValueError("请从联合拟合的 0.3 软组织版本添加表情联动")
    _load_beta(base, load_head())
    return result


def expression(root, blender, *, version=None, scene_fn=None, resolution=None, timeout=180.):
    """Branch an existing 0.3 fit without detecting, realigning or resculpting it."""
    root = Path(root).resolve()
    base = store.version(root, version)
    result = _expression_source(root, base)
    run = store.load(base/"run.json")
    rows = _restore(root, store.load(base/"observations.json"))
    _valid_input(rows)
    _check_sources(rows, missing_allowed=True)
    return _publish(root, rows, blender, base.name, old_fit=result, operation="expression",
                    scene_fn=scene_fn, resolution=resolution or run["resolution"], timeout=timeout,
                    credit=run.get("credit"), recommend=False)


def refine(root, blender, *, version=None, scene_fn=None, resolution=None, timeout=180.,only=None,v02=False):
    """Branch a frozen identity into a candidate. No new fitting or check data."""
    root=Path(root).resolve()
    base=store.version(root,version)
    result=_refine_source(root,base,only)
    run=store.load(base/"run.json")
    rows=_restore(root,store.load(base/"observations.json"))
    _valid_input(rows)
    _check_sources(rows,missing_allowed=True)
    return _publish(root,rows,blender,base.name,old_fit=result,operation="refine",scene_fn=scene_fn,only=only,v02=v02,
                    resolution=resolution or run["resolution"],timeout=timeout,
                    credit=run.get("credit"),recommend=False)


def resume(root, version, blender, *, scene_fn=None, timeout=None, resolution=None):
    """A retry uses a sibling version. Previously written files remain intact."""
    root=Path(root).resolve()
    folder=store._inside(root,Path("versions")/store._version_id(version))
    state=store.state(root)
    run=store.load(folder/"run.json")
    if (run["project_id"] != state["project_id"] or run["version"] != version
            or run["status"] not in ("running","incomplete","ready") or version in state["versions"]):
        raise ValueError("只可续做当前工程未完成的版本")
    if run.get("solver") != _solver_signature() or run.get("fingerprint") != load_head().fingerprint:
        raise ValueError("检测、映射或拟合实现已变化，旧缓存不能直接续做")
    if run.get("environment") != versions():
        raise ValueError("运行环境已变化，请恢复原环境再续做")
    if run["status"] == "ready":
        # An interrupted run.json -> project.json commit is still unregistered.
        store._validate(state,folder,run)
    hashes=run["hashes"]
    parent=run.get("parent")
    if (parent and (parent not in state["versions"] or
            run.get("parent_run_sha256")!=state["versions"][parent])):
        raise ValueError("父版检查点已变化，已保留原文件")
    saved_pair={"fit.npz","solution.json"}.intersection(hashes)
    if ((saved_pair or run.get("stage") in ("fit","scene","review","complete"))
            and len(saved_pair)!=2):
        raise ValueError("旧网格和拟合检查点不一致")
    if "observations.json" not in hashes:
        raise ValueError("没有有效观察检查点")
    for rel, expected in hashes.items():
        file=store._inside(folder,rel)
        if not file.is_file() or store.digest(file) != expected:
            raise ValueError(f"检查点已变化，已保留原文件。{rel}")
    rows=_restore(root,store.load(folder/"observations.json"))
    _valid_input(rows)
    _check_sources(rows,missing_allowed=run.get("operation") in ("capture","refine","tissue","expression"))
    old_fit=None
    if {"fit.npz","solution.json"} <= set(hashes):
        old_fit=store.load(folder/"solution.json")
        if (run.get("tissue_schema")!=old_fit.get("tissue",{}).get("schema")
                or run.get("linkage_schema")!=old_fit.get("linkage",{}).get("schema")):
            raise ValueError("旧网格和拟合检查点不一致")
        if not np.array_equal(_load_beta(folder,load_head()),np.asarray(old_fit["beta"])):
            raise ValueError("旧网格和拟合检查点不一致")
    # Legacy manual candidates have a parent, but no revise precheck.
    if run.get("operation")=="expression":
        if not parent or any(run.get(key) for key in ("classic", "v02", "v03", "only")):
            raise ValueError("旧网格和拟合检查点不一致")
        base = store.version(root, parent)
        source = _expression_source(root, base)
        if rows != _restore(root, store.load(base/"observations.json")):
            raise ValueError("表情候选与原软组织版本不一致")
        if old_fit is None:
            old_fit = source
        else:
            _check_expression_base(source, old_fit)
    elif run.get("operation")=="tissue":
        source=_tissue_source(root,store.version(root,run["parent"]))
        if old_fit is None:
            old_fit=source
    elif run.get("operation")=="refine":
        source=_refine_source(root,store.version(root,run["parent"]),run.get("only"))
        if old_fit is None:
            old_fit=source
    elif run.get("operation")=="capture" or (run.get("parent") and not run.get("precheck")):
        if old_fit is None or old_fit.get("method")!="manual":
            raise ValueError("手改尚未完整保存，请保留工作副本并重新执行 capture")
    return _publish(root,rows,blender,run["parent"],scene_fn=scene_fn,old_fit=old_fit,
                    resumed_from=version,resolution=resolution or run["resolution"],
                    operation=run.get("operation"),classic=run.get("classic",False),only=run.get("only"),
                    v02=run.get("v02",False),v03=run.get("v03",False),
                    timeout=timeout or run["timeout"],credit=run.get("credit"),precheck=run.get("precheck"),
                    recommend=bool(run.get("requested_recommendation") and not state["recommended"]))


def _protocol(head, timeout):
    return dict(algorithm=_solver_signature(), head=head.fingerprint, scoring=SCORING_VERSION,
                alignment=list(ALIGN_ROLES),evaluation=list(CHECK_ROLES),focal_scales=list(FOCAL_SCALES),
                macro=list(MACRO),macro_focal=[1.4],
                timeout=timeout,reference="photo_168_to_152",method="common-visible-points",environment=versions())

def _evaluate(root, folder, *, credit=None):
    head=load_head()
    frozen=store.load(folder/"freeze.json")
    rows=_restore(root,store.load(folder/"observations.json"))
    version_names=list(frozen["versions"])
    target=store.version(root,version_names[-1])
    beta=_load_beta(target,head)
    target_fit = store.load(target/"solution.json")
    current = overlay(head,target_fit)
    previous = head
    baseline=np.zeros_like(beta)
    label="通用底模"
    if len(version_names)>1:
        base_folder=store.version(root,version_names[0])
        baseline=_load_beta(base_folder,head)
        previous = overlay(head,store.load(base_folder/"solution.json"))
        label=version_names[0]
    def checked_alignment(shape, model):
        # Only a completed pass within budget can report no viable poses.
        limit=frozen["protocol"]["timeout"]
        deadline=monotonic()+limit
        views=align(rows,shape,head=model,roles=ALIGN_ROLES,timeout=limit)
        if not views and monotonic()>=deadline:
            raise TimeoutError("检查对齐超过本轮预算")
        return views
    runs=[checked_alignment(x,h) for x,h in ((baseline,previous),(beta,current))]
    coarse = target_fit.get("coarse") if len(version_names)==1 else None
    if coarse and coarse["converged"]:
        coarse = dict(coarse, views=checked_alignment(coarse["beta"],head))
    else:
        coarse = None
    if any(r["status"]=="ok" for r in rows) and not any(runs):
        # If all views failed, retain a human-readable account and no positive claim.
        note="无可靠对齐，未计算独立偏差"
    else:
        note="仅估计机位及逐图表情，头形已冻结"
    kinds=[s["kind"] for s in frozen["sources"]]
    report=write_review(folder/"review",target.name+" · 照片检查",rows,beta,runs[1],baseline,runs[0],
                        head=current,reference_head=previous,check=True,kinds=kinds,base_label=label,credit=credit,
                        coarse=coarse,method=target_fit["method"])
    store.save(folder/"alignment.json",dict(baseline=runs[0],candidate=runs[1],
                                            macro=coarse["views"] if coarse else []))
    paired=0
    if len(version_names)==2:
        from .pair import write_pair
        paired=write_pair(folder/"review",version_names,rows,
                          [(previous,baseline,runs[0]),(current,beta,runs[1])])
    good=[r for r in report["views"] if r["kind"]=="fresh" and r["all"]["common"]>0]
    extra = {}
    if target_fit["method"] == "joint" and "linkage" in target_fit:
        from . import link_score
        review = folder/"review"
        link_score.write(review, head, target_fit, rows, kinds,
                         guide=_archived_guide(target), credit=credit)
        extra = dict(expression_metrics=store.digest(review/"expression-metrics.json"),
                     linkage_review=store.digest(review/"linkage.html"))
    store.save(folder/"result.json",dict(at=store.now(),check_id=folder.name,versions=version_names,
                  note=note,paired_views=paired,compared=len(report["views"]),fresh_views=len(good),skipped=len(report["skipped"]),
                  metrics=store.digest(folder/"review"/"metrics.json"),freeze=store.digest(folder/"freeze.json"), **extra))
    return folder


def check(root, rows, *, version=None, compare_to=None, timeout=180., credit=None):
    root=Path(root).resolve()
    target=store.version(root,version)
    if not rows:
        raise ValueError("检查需要至少一张照片")
    _check_sources(rows)
    folders=[target]
    if compare_to:
        other=store.version(root,compare_to)
        if other == target:
            raise ValueError("比较需要两个不同的版本")
        folders.insert(0,other)
    head=load_head()
    for f in folders:
        _load_beta(f,head)
    frozen=store.freeze(root,folders,_local(root,rows),_protocol(head,timeout))
    return _evaluate(root,frozen,credit=credit)


def resume_check(root, check_id, *, credit=None):
    root=Path(root).resolve()
    if len(check_id)!=13 or not check_id.startswith("c") or not set(check_id[1:])<=set("0123456789abcdef"):
        raise ValueError("检查编号无效")
    frozen=store.load(store._inside(root,Path("checks")/check_id/"freeze.json"))
    protocol=_protocol(load_head(),frozen["protocol"]["timeout"])
    folder=store.resume_check(root,check_id,protocol)
    _check_sources(_restore(root,store.load(folder/"observations.json")),missing_allowed=True)
    return _evaluate(root,folder,credit=credit)


def _excluded(row):
    return (row.get("status") in ("skip","duplicate") and
            ("all" in row.get("option",{}).get("exclude",[]) or
             (row.get("reason")=="no_usable_points" and bool(row.get("option",{}).get("exclude")))))


def _duplicate_options(rows):
    """Only prompt on lost edits. A plain duplicate needs no intervention."""
    originals={r.get("pixel_hash"):r.get("option",{}) for r in rows
               if r.get("status")=="ok" and r.get("pixel_hash")}
    for r in rows:
        if r.get("status")!="duplicate" or r.get("pixel_hash") not in originals or _excluded(r):
            continue
        opt=r.get("option",{})
        old=originals[r["pixel_hash"]]
        changed=any(opt.get(k) and opt.get(k)!=old.get(k)
                    for k in ("corrections","exclude","sparse"))
        roi=opt.get("roi")
        if changed or (roi and roi!=[0,0,r.get("width"),r.get("height")] and roi!=old.get("roi")):
            raise ValueError("同批照片副本带有不同修正，请只提交要使用的那份原图和参数")


def _revision_rows(previous, rows):
    """Replace a source at its first slot, including earlier aliases and explicit removals."""
    def matches(a,b):
        return any(a.get(k) and a[k]==b.get(k) for k in ("sha256","pixel_hash"))
    _duplicate_options(rows)
    merged=list(previous)
    drops=[r for r in rows if _excluded(r)]
    used=False
    for r in rows:
        slots=[j for j,old in enumerate(merged) if matches(r,old)]
        if slots and r.get("status")=="error":
            raise ValueError("原图重新测量失败，请核对要修订的照片和参数")
        if not _excluded(r) and any(matches(r,x) for x in drops):
            continue
        if slots:
            if not _excluded(r) and r["status"]!="ok":
                if r.get("status")!="duplicate":
                    raise ValueError("原图重新测量失败，请核对要修订的照片和参数")
                continue
            merged[slots[0]]=r
            for j in reversed(slots[1:]):
                del merged[j]
            used=True
        else:
            merged.append(r)
            if r["status"]=="ok":
                used=True
    if not used:
        raise ValueError("修订没有可用的新观察或能匹配原图的排除项")
    _valid_input(merged)
    return merged


def revise(root, rows, blender, *, version=None, timeout=180., credit=None, **options):
    """Only explicit revise reaches this path. A new candidate never auto-adopts."""
    root=Path(root).resolve()
    base=store.version(root,version)
    if (store.state(root).get("locked_regions") or
            store.load(base/"solution.json").get("method") == "manual"):
        raise ValueError("存在手改或锁定区域，当前求解器不支持跨版自动合并修形")
    previous=_restore(root,store.load(base/"observations.json"))
    _check_sources(previous,missing_allowed=True)
    previous=_revision_rows(previous,rows)
    pre=check(root,rows,version=base.name,timeout=timeout,credit=credit)
    if credit is None:
        credit=store.load(base/"run.json").get("credit")
    return _publish(root,previous,blender,base.name,timeout=timeout,credit=credit,precheck=pre.name,
                    recommend=False,**options)


def export_obj(root, output, *, version=None):
    """Write an allowlisted local copy of the fitted head surface, in Y-up model cm."""
    folder=store.version(Path(root),version)
    head=load_head()
    v=overlay(head,store.load(folder/"solution.json")).deform(_load_beta(folder,head))
    output=Path(output).resolve()
    if output==Path(root).resolve() or output.is_relative_to(Path(root).resolve()):
        raise ValueError("导出目录须独立于人物工程")
    output.mkdir(parents=True,exist_ok=False)
    mesh=output/"head.obj"
    with mesh.open("x",encoding="ascii",newline="\n") as fp:
        fp.write("# Portrait Fit / Y up / model cm\no NeutralHead\n")
        for x,y,z in v:
            fp.write(f"v {x:.7f} {y:.7f} {z:.7f}\n")
        for face in head.F:
            fp.write("f "+" ".join(str(int(i)+1) for i in face)+"\n")
    source=output/"SOURCE.md"
    source.write_text("# Portrait Fit · "+folder.name+"\n\n"
                      "仅含静态中性头颈表面，Y 轴向上，模型厘米。未打包眼球、人物照片、材质、相机或工作路径。"
                      "人物外形仍可能可辨认。使用者需核实人物与参考照片的授权范围。\n\n"
                      "通用底模来自 [MakeHuman hm08](https://github.com/makehumancommunity/makehuman/blob/master/makehuman/data/3dobjs/base.obj)，"
                      "Data Collection AB、Joel Palmius、Jonas Hauquier 于 2020 年以 [CC0](https://creativecommons.org/publicdomain/zero/1.0/) 发布。"
                      "本工具截取、封口并拟合了头颈。\n",encoding="utf8")
    store.save(output/"manifest.json",dict(version=folder.name,format="OBJ",vertices=len(v),quads=len(head.F),
               hashes={path.name:store.digest(path) for path in (mesh,source)}))
    return output

