"""Offline command dispatch. Delay all scientific imports until the Lab is active."""
import argparse
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import warnings
from uuid import uuid4

from . import store
from prepare_runtime import blender_version, ensure_model, venv_python


ENTRY = Path(__file__).resolve().parents[1] / "portrait.py"
IMAGES = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff", ".avif",
          ".heic", ".heif", ".gif"}
SCENE_COMMANDS = {"new", "revise", "resume", "capture", "refine", "tissue", "expression"}
PHOTO_COMMANDS = {"new", "revise", "check", "compare"}
STORE_COMMANDS = {"status", "review", "adopt", "rollback"}


class UsageError(Exception):
    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


class RuntimeUnavailable(UsageError):
    """An interpreter on disk did not start or did not return a valid result."""


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)

    def error(self, message):
        # argparse quotes the rejected value, including arbitrary filenames.
        # Only return flags declared by this parser, never the supplied text.
        fields = set(re.findall(r"--[a-z0-9-]+", message))
        names = [name for name in self._option_string_actions if name in fields]
        if names:
            raise UsageError("请检查必填参数及取值 " + " ".join(names))
        raise UsageError("无法识别命令或参数，请使用完整参数名并查看 --help")


def _path(value):
    if not value.strip():
        raise UsageError("路径不能为空")
    return Path(value).expanduser()


def _parse(argv):
    shared = Parser(add_help=False, argument_default=argparse.SUPPRESS)
    shared.add_argument("--lab", type=_path, help="独立运行目录 PortraitFit-Lab")
    shared.add_argument("--blender", type=_path, help="Blender 可执行文件")
    parser = Parser(parents=[shared], description="用本地照片生成和复核可编辑的中性头模。")
    commands = parser.add_subparsers(dest="verb", required=True, metavar="命令")
    flags = set()
    for verb, description in (
        ("doctor", "离线核验运行环境，不安装或下载"),
        ("new", "在新目录或空目录创建人物工程"),
        ("check", "冻结头形，仅用照片检查指定版本"),
        ("revise", "先检查，再旁路创建候选版本"),
        ("refine", "固定已有版本的大形与相机，另存局部精修候选"),
        ("tissue", "保留 0.2 精修与机位，另存软组织候选"),
        ("expression", "保留 0.3 中性头与机位，另存逐照表情联动候选"),
        ("look-review", "复核已存外观，可与另一份外观在同一机位并排看"),
        ("look", "保留原模型，在新目录生成皮肤、眉睫、发型和同机位对照"),
        ("compare", "在同一批检查照上比较两个已有版本"),
        ("status", "查看推荐、采用、候选和中断记录"),
        ("review", "只读复核已有版本的模型、神韵、软组织、表情联动和原照片状态"),
        ("adopt", "明确采用已完成的版本"),
        ("rollback", "将采用指针回退到指定版本"),
        ("traits", "用建模照的可见测点核对本版个体比例，报告写在工程外"),
        ("export", "在独立新目录导出静态 OBJ 头颈"),
        ("resume", "从未完成的版本续做，保留原目录"),
        ("resume-check", "继续原冻结检查，不重新取照"),
        ("capture", "从另存的 Blender 工作副本提取手改，创建候选版本"),
    ):
        cmd = commands.add_parser(verb, parents=[shared], help=description, description=description)
        if verb != "doctor":
            cmd.add_argument("--project", type=_path, required=True, help="人物工程目录")
        if verb=="review":
            cmd.add_argument("--feedback",type=_path,help="同版建模照的神韵、软组织或表情联动匿名反馈 JSON，只读汇总，不接收补照票")
        if verb=="look-review":
            cmd.add_argument("--look", type=_path, required=True, help="已有外观目录")
            cmd.add_argument("--before", type=_path, help="可选，来自相同主工程和版本的另一份外观目录")
        if verb=="look":
            cmd.add_argument("--anchor", help="用于取色和发型的建模照，如 P01。默认自动选择")
            cmd.add_argument("--views", nargs="+", help="除取色照外要渲染的建模照编号，如 P02 P04，或 all")
            cmd.add_argument("--check-id", help="可选，重演同版已完成的表情补照检查，外观冻结")
            cmd.add_argument("--style", choices=["auto","parted","bob","fringe","swept","tucked","crop","coils","none"],
                             default="auto", help="自动估计或指定参考发型")
            cmd.add_argument("--part", type=float, help="中长发发缝左右偏移，范围 -3 至 3 模型厘米")
            cmd.add_argument("--stubble", type=float, default=0., help="短胡茬密度 0 至 1，默认关闭")
            cmd.add_argument("--beard", choices=["auto","none","moustache","goatee","short","full"],
                             default="auto", help="有明显证据时估计胡须，可指定类型或关闭")
            cmd.add_argument("--lashes", type=float, help="睫毛强度 0.4 至 1.6，默认按眼裂宽度调整")
            cmd.add_argument("--light-study", action="store_true", help="另试一套接近取色照明暗的灯光，保留原棚灯")
            cmd.add_argument("--device", choices=["auto","cpu"], default="auto", help="自动探测显卡，或使用 CPU")
            cmd.add_argument("--resolution", type=int, default=896, help="对照静帧边长 256 至 3072，默认 896")
            cmd.add_argument("--samples", type=int, default=32, help="Cycles 采样上限 4 至 512，默认 32")
            cmd.add_argument("--timeout", type=float, default=1800., help="单次外观制作预算，默认 1800 秒")
        if verb=="traits":
            cmd.add_argument("--lip-study", action="store_true",
                             help="若多个拍摄组都支持唇缘厚薄调整，另存 Blender 试调副本")
        if verb=="refine":
            cmd.add_argument("--only",nargs="+",choices=["eyes","nose","lips","chin","jaw"],
                             help="从原大形仅重算列出的 0.2 分区，撤去其他精修和软组织层")
        if verb in ("new", "revise", "refine"):
            mode = cmd.add_mutually_exclusive_group()
            if verb != "refine":
                mode.add_argument("--classic", action="store_true", help="仅用 0.1 大形与原有五官控制，保留旧版眉形")
                mode.add_argument("--v03", action="store_true", help="保留 0.3 软组织与原有动作，跳过 0.4 表情联动")
            mode.add_argument("--v02", action="store_true", help="仅精修至 0.2，跳过 0.3 软组织与逐照动作")
        if verb == "new":
            cmd.add_argument("--small-faces",action="store_true",help="单人远景未检出脸时尝试多个局部画幅")
        if verb in PHOTO_COMMANDS:
            cmd.add_argument("--photos", type=_path, nargs="+", required=True,
                             help="一张或多张照片，也可给目录，只读取首层图片")
            cmd.add_argument("--options", type=_path, help="按路径或文件名设置的 UTF-8 JSON 文件")
            cmd.add_argument("--group", help="统一指定这批照片的拍摄组，覆盖逐图设置")
        if verb in PHOTO_COMMANDS or verb == "resume-check":
            cmd.add_argument("--credit", help="报告署名")
        if verb in PHOTO_COMMANDS | SCENE_COMMANDS:
            cmd.add_argument("--timeout", type=float, default=None if verb == "resume" else 180.,
                             help="计算时限（秒），默认 180，续做默认沿用原值")
        if verb in SCENE_COMMANDS:
            cmd.add_argument("--resolution", type=int, default=None if verb in ("resume","refine","tissue","expression") else 800,
                             help="中性视图边长（像素），续做、精修或添加软组织、表情联动时沿用原值，其他默认 800")
        if verb not in {"doctor", "new", "status", "resume-check"}:
            cmd.add_argument("--version", type=store._version_id,
                             required=verb in {"compare", "resume", "adopt", "rollback"},
                             help="版本号，如 v002。省略时优先使用已采用版本，其次为推荐版本")
        if verb == "compare":
            cmd.add_argument("--against", type=store._version_id, required=True, help="基准版本号，如 v001")
        elif verb in {"export","traits","look","look-review"}:
            cmd.add_argument("--out", type=_path, required=True, help="工程之外尚不存在的目录")
        elif verb == "resume-check":
            cmd.add_argument("--check-id", required=True, help="原冻结检查编号")
        elif verb == "capture":
            cmd.add_argument("--edited", type=_path, required=True, help="另存的 .blend 工作副本")
        flags.update(cmd._option_string_actions)
    # Global flags can occur on either side of the verb. argparse otherwise
    # silently takes the last value, even for the project or adoption target.
    seen = set()
    for token in argv:
        name = token.partition("=")[0]
        if name == "-h":
            name = "--help"
        if name not in flags:
            continue
        if name in seen:
            hint = "，多张照片请跟在同一个 --photos 后" if name == "--photos" else ""
            raise UsageError(f"{name} 只能指定一次{hint}")
        seen.add(name)
    args = parser.parse_args(argv)
    if args.verb=="review" and args.feedback is not None and not args.version:
        raise UsageError("匿名反馈没有工程标识，请显式指定对应的 --version")
    if getattr(args, "timeout", None) is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        raise UsageError("--timeout 必须为有限正数")
    if getattr(args, "resolution", None) is not None and not 4 <= args.resolution <= 65536:
        raise UsageError("--resolution 必须在 4 到 65536 像素之间")
    return args


def _mapping(path, label):
    try:
        data = store.load(path)
    except (OSError, ValueError) as exc:
        raise UsageError(f"无法读取 {label}，请检查路径和 UTF-8 JSON 格式") from exc
    if not isinstance(data, dict):
        raise UsageError(f"{label} 应为 JSON 对象")
    return data


def _runtime(args):
    path = ENTRY.parents[1] / "runtime.json"
    lab = getattr(args, "lab", None) or os.getenv("PORTRAIT_FIT_LAB")
    blender = getattr(args, "blender", None) or os.getenv("BLENDER_EXE")
    if path.is_file() and (not lab or not blender):
        config = _mapping(path, "runtime.json")
        lab = lab or config.get("lab")
        blender = blender or config.get("blender")
    if any(p is not None and (not isinstance(p, (Path, str)) or not str(p).strip()) for p in (lab, blender)):
        raise UsageError("请检查运行目录和 Blender 的路径配置")
    # ENTRY can also live in a standalone installed skill.
    lab = Path(lab or ENTRY.parents[3] / "PortraitFit-Lab").expanduser().resolve()
    blender = blender or shutil.which("blender")
    return lab, Path(blender).expanduser().resolve() if blender else None


def _active_lab(lab):
    return venv_python(lab).is_file() and (lab / "venv" / "pyvenv.cfg").is_file()


def _restart(lab, argv):
    if not _active_lab(lab) or Path(sys.prefix).resolve() == (lab / "venv").resolve():
        return None
    if os.getenv("_PORTRAIT_FIT_RESTART"):
        raise RuntimeUnavailable("无法切换到指定的独立 Python 环境，请用 prepare_runtime.py --check 核验")
    cmd = [str(venv_python(lab)), "-B", "-X", "utf8", str(ENTRY), *argv]
    # A moved Windows base installation can leave an existing but unusable
    # venv launcher. Keep its private diagnostics off both public streams.
    token = uuid4().hex
    try:
        job = subprocess.run(cmd, env=dict(os.environ, _PORTRAIT_FIT_RESTART=token),
                             capture_output=True, encoding="utf8", errors="replace")
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeUnavailable("独立 Python 无法启动，请用 prepare_runtime.py --check 核验运行环境") from exc
    for line in reversed(job.stdout.split("\n")):
        if token not in line:
            continue
        try:
            reply = json.loads(line)
        except ValueError:
            continue
        if (isinstance(reply, dict) and reply.pop("_handoff", None) == token
                and type(reply.get("ok")) is bool and isinstance(reply.get("message"), str)
                and reply["message"] and job.returncode == (0 if reply["ok"] else 1)):
            return reply
    raise RuntimeUnavailable("独立 Python 未返回有效结果，请核验运行环境并用 status 检查工程进度")


def _probe_blender(blender):
    if blender and blender.is_file():
        try:
            output = subprocess.run([str(blender), "--version"], capture_output=True, check=True,
                                    timeout=40, encoding="utf8", errors="replace").stdout
            return blender_version(output)
        except (OSError, subprocess.SubprocessError):
            pass
    return None, "未找到 Blender 或无法读取版本，请用 --blender 指定"


def _doctor(lab, blender, *, runtime_error=None):
    """Independent probes keep a missing dependency from hiding other failures."""
    active = not runtime_error and _active_lab(lab)
    modules = {}
    result = dict(skill_version="0.5",lab=str(lab) if active else None, python=sys.version.split()[0] if active else None,
                  modules=modules, detector=False, head=False, linkage=False, blender=None)
    problems = []
    try:
        ensure_model(lab, None, offline=True)
        result["detector"] = True
    except (OSError, ValueError):
        problems.append("检测器缺失或 SHA-256 不符")
    if not active:
        problems.append(runtime_error or "缺少独立 Python 环境，尚未核验依赖和头模")
    else:
        for name in ("numpy", "scipy", "cv2", "mediapipe", "PIL", "threadpoolctl"):
            try:
                module = importlib.import_module(name)
                if name == "cv2" and not hasattr(module, "SIFT_create"):
                    raise ImportError
                modules[name] = getattr(module, "__version__", "已加载")
            except Exception:
                modules[name] = None
                problems.append(name + " 未安装或无法加载")
        try:
            from .head import load_head
            head = load_head()
            result["head"] = True
        except Exception:
            problems.append("通用头模缺失或校验失败")
        else:
            try:
                from . import linkage
                linkage.check_assets(head)
                result["linkage"] = True
            except Exception:
                problems.append("表情联动资源缺失或校验失败")
    result["hair_segmenter"] = "optional"
    if active and modules.get("cv2") and modules.get("numpy"):
        from .look_sample import MODEL, MODEL_SHA
        segmenter = lab / "assets" / MODEL
        if segmenter.is_file():
            try:
                result["hair_segmenter"] = "verified" if store.digest(segmenter) == MODEL_SHA else "invalid"
            except OSError:
                result["hair_segmenter"] = "invalid"
    result["blender"], problem = _probe_blender(blender)
    if problem:
        problems.append(problem)
    return dict(result, ok=not problems, message="，".join(problems) or "本地环境校验通过")


def _skip(code, reason):
    # Third-party exceptions may include image paths or coordinates. Report categories only.
    if reason not in {
        "multiple_faces", "no_face", "no_usable_points", "same_pixels_or_flip", "duplicate",
        "alignment_incomplete", "implausible_pose", "no_plausible_pose", "insufficient_anchors",
        "invalid_scale", "insufficient_visible_anchors", "implausible_solution", "missing_pnp_seed",
        "extreme_opening", "repeated_expression_boundary", "repeated_shape_or_focal_boundary", "invalid_neutral_geometry",
    }:
        reason = {
            "FileNotFoundError": "missing_file", "PermissionError": "access_denied",
            "OSError": "image_read_error", "UnidentifiedImageError": "unreadable_image",
            "ValueError": "invalid_image_or_options", "TimeoutError": "timeout",
            "RuntimeError": "detector_error",
        }.get(str(reason).partition(":")[0], "observation_or_alignment_error")
    return dict(id=code, reason=reason)


def _observe(args, lab):
    from .observe import observe
    paths = []
    for path in args.photos:
        if path.is_dir():
            paths.extend(sorted((f for f in path.iterdir() if f.is_file() and f.suffix.lower() in IMAGES),
                                key=lambda f: f.name.casefold()))
        else:
            paths.append(path)
    if not paths:
        raise UsageError("--photos 没有可读取的照片，请指定图片或含图片的目录")
    options = _mapping(args.options, "--options") if args.options else {}
    if args.group is not None:
        config = {Path(key): value for key, value in options.items()}
        options = {}
        for path in paths:
            item = config.get(path.resolve(), config.get(path, config.get(Path(path.name), {})))
            options[path.resolve()] = dict(item, group=args.group) if isinstance(item, dict) else item
    rows = observe(paths, lab / "assets" / "face_landmarker.task", options=options)
    if args.verb=="new" and getattr(args,"small_faces",False):
        from .recovery import retry
        rows=retry(rows, lab / "assets" / "face_landmarker.task")
    from .workflow import _duplicate_options
    _duplicate_options(rows)
    if args.verb == "revise":
        from .workflow import _excluded
        if any(_excluded(r) for r in rows):
            return rows
    if not any(r["status"] == "ok" for r in rows):
        skipped = [_skip(f"P{i:02d}", r.get("reason")) for i, r in enumerate(rows, 1)]
        raise UsageError("没有可用面部测点，请检查照片、多人目标或逐图设置",
                         count=len(rows), valid_views=0, skipped_count=len(skipped), skipped=skipped)
    return rows


def _summary(folder, *, scene):
    review = folder / "review"
    metrics = store.load(review / "metrics.json")
    skipped = [_skip(r["id"], r["reason"]) for r in metrics["skipped"]]
    coverage = metrics["coverage"]
    weak = [key for key, item in coverage.items() if not item["depth_supported"]]
    result = dict(report=str(review / "index.html"), count=metrics["count"],
                  valid_views=len(metrics["views"]), skipped_count=len(skipped), skipped=skipped,
                  depth_insufficient=weak, depth_supported=bool(coverage) and not weak)
    if scene:
        result.update(version=folder.name, model=str(folder / "head.blend"),
                      window_views=sum(v.get("source")=="detector_window" for v in metrics["views"]))
        if "likeness" in metrics:
            info=metrics["likeness"]
            result.update(likeness_review=str(review/"likeness.html"),
                          refined_regions=info["applied"],gaze_views=info["gaze_views"],
                          pose_views=info.get("pose_views",0))
        if "tissue" in metrics:
            layer = metrics["tissue"]
            applied = [name for name, item in layer["regions"].items()
                       if layer["applied"] and item["peak_mm"] > 0]
            result.update(tissue_review=str(review / "tissue.html"), tissue_regions=applied,
                          motion_views=layer["motion_views"],
                          tissue_depth_regions=[k for k in applied if layer["regions"][k].get("depth")])
        if ((review / "linkage.html").is_file()
                and "review/linkage.html" in store.load(folder / "run.json")["hashes"]):
            result["linkage_review"] = str(review / "linkage.html")
        if metrics.get("method")=="manual":
            diagnostics=store.load(folder/"solution.json").get("diagnostics",{})
            for field in ("dropped_actions","dropped_motion","dropped_linkage"):
                if diagnostics.get(field):
                    result[field]=[f"P{i+1:02d}" for i in diagnostics[field]]
    else:
        check = store.load(folder / "result.json")
        result.update(version=check["versions"][-1], versions=check["versions"], check_id=folder.name,
                      check_dir=str(folder), fresh_views=check["fresh_views"])
        if check.get("paired_views"):
            result.update(blind_review=str(review / "pair.html"), paired_views=check["paired_views"])
        files = {"linkage_review": review / "linkage.html",
                 "expression_metrics": review / "expression-metrics.json"}
        try:
            verified = all(check.get(key) and path.is_file() and path.resolve() == path.absolute()
                           and store.digest(path) == check[key] for key, path in files.items())
        except OSError:
            verified = False
        if verified:
            result["expression_status"] = "verified"
            result.update({key: str(path) for key, path in files.items()})
        elif any(k in check for k in files):
            result["expression_status"] = "unverified"
        else:
            result["expression_status"] = "not_requested"
    return result


def _unique_fields(pairs):
    # A repeated field in a ballot must not silently replace the first answer.
    item = dict(pairs)
    if len(item) != len(pairs):
        raise ValueError
    return item


def _vote_choice(vote, sides):
    choice = vote["choice"]
    if choice not in ("A", "B", "neither", "same"):
        raise ValueError
    selected = sides[choice] if choice in ("A", "B") else None
    if vote["selected"] != selected:
        raise ValueError
    return selected or choice


def _paired_feedback(data, modes, versions, note):
    """A/B can differ between photos, but both views of one photo share sides."""
    if set(data) != {"context", "votes"}:
        raise ValueError
    choices = {mode: {key: [] for key in (*versions, "neither", "same")} for mode in modes}
    seen, order = set(), {}
    for vote in data["votes"]:
        if set(vote) != {"id", "mode", "A", "B", "choice", "selected"}:
            raise ValueError
        key, mode = vote["id"], vote["mode"]
        if (not re.fullmatch(r"P[0-9]{1,8}", key) or mode not in choices or key not in modes[mode]
                or (key, mode) in seen or {vote["A"], vote["B"]} != set(versions)
                or (key in order and order[key] != vote["A"])):
            raise ValueError
        order[key] = vote["A"]
        choices[mode][_vote_choice(vote, vote)].append(key)
        seen.add((key, mode))
    return dict(context=data["context"], choices=choices, version_verified=False, note=note)


def _tissue_feedback(data, modes):
    return _paired_feedback(data, modes, ("0.2", "0.3"),
                            "匿名反馈不含工程标识，需另核对来源。照片神态和中性脸型分别汇总，仅代表建模照上的主观判断。")


def _feedback(path, available, *, tissue_modes=None, linkage_check=None):
    """Parse only the public, anonymous vote fields. A vote cannot select a version."""
    choices={key:[] for key in ("before","after","neither","same")}
    seen=set()
    try:
        if str(path).replace("\\","/").startswith("//") or path.stat().st_size>262144:
            raise ValueError
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_fields)
        if not isinstance(data, dict) or not isinstance(data.get("votes"), list) or not data["votes"]:
            raise ValueError
        if data["context"] == "linkage_check_photo_review":
            raise UsageError("这是补照检查反馈，不能汇入建模照的表情联动判断")
        if data["context"] == "linkage_fit_photo_review":
            if linkage_check is None:
                raise UsageError("此版没有建模照表情联动对照页，不能对应这份反馈")
            ids = linkage_check()
            report = _paired_feedback(data, {"spirit": ids, "shape": ids}, ("original", "linked"),
                                      "匿名反馈不含工程标识，需另核对来源。分开汇总神态和表情下的形态，仅代表建模照上的主观判断。")
            report["counts"] = {mode: {key: len(items) for key, items in choices.items()}
                                for mode, choices in report["choices"].items()}
            return report
        if data["context"] == "tissue_fit_photo_review":
            if tissue_modes is None:
                raise UsageError("此版没有软组织对照页，不能对应这份反馈")
            return _tissue_feedback(data, tissue_modes)
        if (set(data)!={"context","reviewer","A","B","votes"}
                or data["context"]!="fit_photo_review"
                or data["reviewer"] not in ("self","familiar","other","unspecified")
                or {data["A"],data["B"]}!={"before","after"}):
            raise ValueError
        for vote in data["votes"]:
            if set(vote)!={"id","choice","selected"}:
                raise ValueError
            key = vote["id"]
            if not re.fullmatch(r"P[0-9]{1,8}", key) or key in seen or key not in available:
                raise ValueError
            choices[_vote_choice(vote, data)].append(key)
            seen.add(key)
        return dict(reviewer=data["reviewer"],choices=choices,version_verified=False,
                    note="匿名反馈不含工程标识，需另核对来源。仅代表建模照上的主观判断。")
    except (KeyError,ValueError,TypeError,OSError,RecursionError) as exc:
        raise UsageError("反馈格式、照片编号、原照状态或可选模式不符。请保留原文件，先用不带反馈的 review 核对原照") from exc


def _linkage_summary(fit, proof):
    """Count retained controls from the signed solution, without importing the solver."""
    fields = ("eyes", "fold", "cheek", "mouth")
    regions = dict.fromkeys(fields, 0)
    active = {}
    info = fit["linkage"]
    joint_edges = joint_views = prior_views = 0
    seen = set()
    for view, note in zip(fit["views"], info["views"], strict=True):
        i = view["index"]
        parts = view.get("linkage", {}).get("parts", {})
        used = {name for name in fields if note["regions"][name]["applied"] is True}
        if i in seen or i != note["index"] or used != set(parts):
            raise ValueError("联动汇总与快照不符")
        seen.add(i)
        if not used:
            continue
        active[f"P{i+1:02d}"] = used
        for name in used:
            regions[name] += 1
        # Each accepted side-specific pair contributes once. Two unrelated
        # active regions alone are not evidence that they drove one another.
        edges = note.get("joint_edges", [])
        joint_edges += len(edges)
        joint_views += bool(edges)
        prior_views += note.get("prior_used") is True
    if info.get("schema") != "linkage-1" or info.get("applied") is not bool(active):
        raise ValueError("联动状态不一致")
    snapshots = proof.get("linkage_snapshots")
    reset = proof.get("linkage_reset_roundtrip")
    reopen = dict(ok=proof.get("ok") is True,
                  snapshots=snapshots if type(snapshots) is int else None,
                  reset_roundtrip=reset if type(reset) is bool else None,
                  controls=[k for k in fields if k in proof.get("linkage_controls", [])])
    summary = dict(applied=bool(active), views=len(seen), changed_views=len(active),
                   region_counts=regions, joint_edges=joint_edges, joint_views=joint_views,
                   prior_used_views=prior_views, reopen=reopen)
    if fit.get("method") == "manual":
        summary["diagnostics_scope"] = "before_manual_edit"
    return summary, active


def _linkage_vote_ids(folder, active, available):
    """Read only registered fit-page data. Never execute HTML or follow image URLs.

    store.version has checked each registered file against this manifest. A
    photo with identical rendered bytes is not votable even if its mesh moved.
    """
    hashes = store.load(folder / "run.json")["hashes"]
    if not {"solution.json", "review/linkage.html", "review/metrics.json"} <= hashes.keys():
        raise ValueError
    page = (folder / "review/linkage.html").read_text(encoding="utf8")
    match = re.search(r'<script type="application/json" id="dataset">(.*?)</script>', page, re.S)
    if not match:
        raise ValueError
    data = json.loads(match[1], object_pairs_hook=_unique_fields)
    # The first fit-only template predates the explicit page context field.
    if not isinstance(data, dict) or data.get("context", "linkage_fit_photo_review") != "linkage_fit_photo_review":
        raise ValueError
    seen, votable = set(), set()
    for card in data["cards"]:
        key = card["id"]
        if key in seen:
            raise ValueError
        seen.add(key)
        if key not in active or key not in available or not card.get("ref"):
            continue
        if {k for k, v in card["regions"].items() if v["applied"] is True} != active[key]:
            raise ValueError
        old, new = card["snapshot"]
        if old == new:
            continue
        digests = []
        for name in (old, new):
            if not isinstance(name, str):
                raise ValueError
            digest = hashes["review/" + name]
            if name != f"linkage-{int(key[1:]):03d}-{digest[:16]}.png":
                raise ValueError
            digests.append(digest)
        if digests[0] != digests[1]:
            votable.add(key)
    return votable


def _review(root,version,feedback):
    """Read existing evidence without launching a solver or creating a check."""
    folder=store.version(root,version)
    result=_summary(folder,scene=True)
    metrics=store.load(folder/"review/metrics.json")
    proof=store.load(folder/"reopen.json")
    fit=store.load(folder/"solution.json")
    local=proof.get("local_controls",[])
    result.update(method=fit["method"],local_controls=local,
                  volume_controls=proof.get("volume_controls", []),
                  tissue_controls=proof.get("tissue_controls", []),
                  motion_snapshots=proof.get("motion_snapshots", 0),
                  message="已只读核对该版模型、记录与原照状态，没有新建或采用版本")
    info=metrics.get("likeness")
    if info is not None:
        fields=("views","groups","asymmetry","depth","reason")
        result["regions"]={name:{k:r[k] for k in fields if k in r}
                           for name,r in info["regions"].items()}
        result["cues"]={"brows":bool(proof.get("brows")),
                        "brow_shading":bool(proof.get("brow_shading")),
                        "tone":bool(proof.get("tone_snapshots"))}
    layer = metrics.get("tissue")
    if layer is not None:
        fields = ("views", "groups", "peak_mm", "reason", "depth")
        regions = {name: {k: r[k] for k in fields if k in r} for name, r in layer["regions"].items()}
        result["tissue"] = dict(applied=layer["applied"], applied_count=len(result["tissue_regions"]),
                                regions=regions, views=layer["views"], reference_views=layer["reference_views"],
                                motion_views=layer["motion_views"])
    active = None
    if "linkage" in fit:
        result["linkage"], active = _linkage_summary(fit, proof)
    missing,changed=[],[]
    rows=store.load(folder/"observations.json")
    available=set()
    for v in metrics["views"]:
        key=f'P{v["index"]+1:02d}'
        if v.get("reference_ok", True):
            available.add(key)
        row=rows[v["index"]]
        raw=str(row.get("path") or "")
        try:
            p=root/raw
            if (not raw or str(p).replace("\\","/").startswith("//") or not p.is_file()):
                missing.append(key)
            elif store.digest(p)!=row.get("sha256"):
                changed.append(key)
        except (ValueError,OSError):
            missing.append(key)
    result["reference_check"]=dict(missing=missing,changed=changed)
    if feedback is not None:
        # Votes refer to the original photograph, not a file which may have
        # replaced it since the review page was generated. Apply this to
        # legacy likeness and tissue ballots as well as linkage ballots.
        available.difference_update(missing, changed)
        if info is None and layer is None and active is None:
            raise UsageError("此版没有神韵页，不能对应这份反馈")
        modes = None
        if layer is not None:
            # The page disables voting when both renderings are identical.
            neutral = available if result["tissue_regions"] else set()
            snapshots = neutral.copy()
            if not neutral and layer["motion_views"]:
                for view in fit["views"]:
                    offsets = (view.get("motion") or {}).get("offsets", [])
                    if any(any(delta) for delta in offsets):
                        snapshots.add(f'P{view["index"]+1:02d}')
            modes = {"neutral": neutral, "snapshot": snapshots & available}
        check = None
        if active is not None and "linkage_review" in result:
            def check():
                return _linkage_vote_ids(folder, active, available)
        result["feedback"] = _feedback(feedback, available if info is not None else set(),
                                       tissue_modes=modes, linkage_check=check)
    return result


def _status(root, state):
    versions = store._inside(root, "versions")
    checks = store._inside(root, "checks")
    pending = [p.name for p in sorted(versions.iterdir()) if p.name not in state["versions"]
               and re.fullmatch(r"v[0-9]{3,8}", p.name) and (p / "run.json").is_file()]
    frozen = [p.name for p in sorted(checks.iterdir()) if re.fullmatch(r"c[0-9a-f]{12}", p.name)
              and (p / "freeze.json").is_file() and not (p / "result.json").exists()]
    result = dict(message="已读取工程记录", recommended=state["recommended"], adopted=state["adopted"],
                  versions=list(state["versions"]), unfinished_versions=pending, unfinished_checks=frozen)
    # Status must remain available even when a particular model is incomplete
    # or damaged. Check just the signed page references, without reading .blends.
    pages = {}
    for name, expected in state["versions"].items():
        try:
            folder = store._inside(versions, store._version_id(name))
            page = store._inside(folder, "review/linkage.html")
            run = store._inside(folder, "run.json")
            if (page.is_file() and store.digest(run) == expected
                    and store.load(run)["hashes"].get("review/linkage.html") == store.digest(page)):
                pages[name] = str(page)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if pages:
        result["linkage_reviews"] = pages
        current = state["adopted"] or state["recommended"]
        if current in pages:
            result["linkage_review"] = pages[current]
    return result


def _dispatch(args, lab, blender):
    verb = args.verb
    root = args.project.resolve()
    if verb == "new":
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise UsageError("新建工程需要新目录或空目录，已有内容保持不变")
    else:
        state = store.state(root)
        if verb == "status":
            return _status(root, state)
        if verb == "review":
            return _review(root,args.version,args.feedback)
        if verb in {"adopt", "rollback"}:
            name = store.select(root, args.version, action=verb)
            return dict(message="已采用指定版本" if verb == "adopt" else "已回退到指定版本", version=name)
    if not _active_lab(lab):
        raise UsageError("缺少独立 Python 环境，请检查 --lab 或用 prepare_runtime.py 准备环境")
    if verb in SCENE_COMMANDS or verb == "look":
        _, problem = _probe_blender(blender)
        if problem:
            raise UsageError(problem)

    from . import workflow
    if verb == "look-review":
        from . import look_review, look_model
        return look_review.rebuild(root,args.look,args.out,before=args.before,version=args.version,
                                   model_path=lab/"assets"/look_model.MODEL)
    if verb == "look":
        from . import look
        options = {name:getattr(args, name) for name in ("version", "anchor", "views", "check_id",
                   "style", "part", "stubble", "lashes", "beard", "resolution", "samples", "device", "timeout", "light_study")}
        return look.create(root, args.out, blender, lab, **options)
    if verb == "traits":
        from . import traits
        out = args.out.resolve()
        if out == root or out.is_relative_to(root) or out.exists():
            raise UsageError("比例复核需要工程之外尚不存在的目录")
        if args.lip_study:
            _,problem=_probe_blender(blender)
            if problem:
                raise UsageError(problem)
            return traits.write(root,out,version=args.version,trial_blender=blender)
        return traits.write(root,out,version=args.version)
    if verb == "export":
        output = workflow.export_obj(root, args.out, version=args.version)
        manifest = store.load(output / "manifest.json")
        return dict(message="已导出静态头颈表面", version=manifest["version"], model=str(output / "head.obj"),
                    vertices=manifest["vertices"], quads=manifest["quads"])
    if verb in PHOTO_COMMANDS:
        if verb != "new":
            target = store.version(root, args.version)
            if verb == "compare":
                store.version(root, args.against)
                if args.against == args.version:
                    raise UsageError("比较需要两个不同的版本")
        rows = _observe(args, lab)
        options = dict(timeout=args.timeout, credit=args.credit)
        if getattr(args,"classic",False):
            options["classic"]=True
        if getattr(args, "v02", False):
            options["v02"] = True
        if getattr(args, "v03", False):
            options["v03"] = True
        if verb == "new":
            folder = workflow.build(root, rows, blender, resolution=args.resolution, **options)
        elif verb == "revise":
            folder = workflow.revise(root, rows, blender, version=target.name, resolution=args.resolution, **options)
        else:
            folder = workflow.check(root, rows, version=target.name, compare_to=getattr(args, "against", None),
                                    **options)
    elif verb == "resume-check":
        folder = workflow.resume_check(root, args.check_id, credit=args.credit)
    elif verb == "resume":
        folder = workflow.resume(root, args.version, blender, timeout=args.timeout, resolution=args.resolution)
    elif verb == "refine":
        options = {"v02": True} if args.v02 else {}
        folder=workflow.refine(root,blender,version=args.version,resolution=args.resolution,timeout=args.timeout,
                               only=args.only, **options)
    elif verb == "tissue":
        folder = workflow.tissue(root, blender, version=args.version, resolution=args.resolution,
                                 timeout=args.timeout)
    elif verb == "expression":
        folder = workflow.expression(root, blender, version=args.version, resolution=args.resolution,
                                     timeout=args.timeout)
    elif verb == "capture":
        from .manual import capture
        folder = capture(root, args.edited, blender, version=args.version,
                         resolution=args.resolution, timeout=args.timeout)
    else:
        raise UsageError("未知操作，请查看 --help")
    result = _summary(folder, scene=verb in SCENE_COMMANDS)
    if verb in SCENE_COMMANDS:
        message = {"refine": "已另存精修候选，未改变采用与推荐版本",
                   "tissue": "已另存软组织候选，未改变采用与推荐版本",
                   "expression": "已另存表情联动候选，未改变采用与推荐版本"}.get(verb, "已生成新的可编辑头模")
    else:
        message = "已完成冻结检查" if result["valid_views"] else "无可比较视图，请查看检查报告"
    return dict(result, message=message)


_SAFE_NOTES = (
    "长胡须和短胡茬请分开指定", "缺少可附着的胡须区域",
    "外观导出需要工程和 Skill 之外尚不存在的独立目录", "外观设置超限，请检查分辨率、采样、发缝、睫毛或胡茬",
    "补照检查与该版不匹配，或检查记录不完整", "取色需选择已有机位的清晰建模照，如 P01，不接受检查照",
    "机位须为本版有效且不重复的建模照编号，或单独使用 all", "这次检查没有可重演的新拍摄组机位",
    "外观复核只读取本地原件", "外观导出与复核文件不一致", "外观制作期间来源版本或检查记录已变更",
    "取色原件缺失、改变或不可用，请先核对这个版本的原照", "有效肤色样本不足，请改选清晰且光线均匀的外观参考",
    "人像分割模型摘要不符，未加载", "人像分割模型未返回六个有效通道",
    "同批照片副本带有不同修正，请只提交要使用的那份原图和参数",
    "运行环境已变化，请恢复原环境再续做", "手改尚未完整保存，请保留工作副本并重新执行 capture",
    "原图重新测量失败，请核对要修订的照片和参数", "修订没有可用的新观察或能匹配原图的排除项",
    "没有可用面部测点，请检查清晰度、多人目标或侧面稀疏标注",
    "文件位置超出工程目录", "项目清单不兼容", "版本号应为 v001 等明确编号",
    "尚无已核验的版本，不会自动启动拟合", "该版本未登记或清单有改动", "该版本尚未完成",
    "本轮场景重开验证未通过", "场景重开证据与本轮建场不符", "建场输入在渲染期间发生变化，暂停发布",
    "原图已变更或缺失，拒绝按同名替代", "没有可靠的收敛解，已保留诊断",
    "父版检查点已变化，已保留原文件",
    "通用头模版本、映射或形变场不相容", "模型参数与落盘网格不符",
    "只可续做当前工程未完成的版本", "检测、映射或拟合实现已变化，旧缓存不能直接续做",
    "没有有效观察检查点", "检查点已变化，已保留原文件", "旧网格和拟合检查点不一致",
    "检查编号无效", "只能续做同一项未完成的冻结检查", "冻结的检查版本已变化",
    "既有检查的观察档丢失或变更，不能重置首次验证记录", "导出目录须独立于人物工程",
    "存在手改或锁定区域，当前求解器不支持跨版自动合并修形",
    "请选择版本目录之外，用另存为创建的 Blender 工作副本", "无法验证同一基底的中性手改",
    "读取期间工作副本或原版本发生变化", "工作副本没有新的 Edit 或 Shape 修正",
    "中性修形出现翻面、眼睑塌陷或唇缘反转", "自动精修层损坏或与当前底模不兼容",
    "这个版本已经做过自动精修，请使用原始版本或明确补照修订",
    "大形降级版本缺少稳定的局部结构，请先补照修订再精修",
    "当前版本已有软组织层，请勿重复叠加", "请从联合拟合的精修版本添加软组织层",
    "软组织分区损坏或与当前底模不兼容",
    "当前版本已有表情联动层，请勿重复叠加", "请从联合拟合的 0.3 软组织版本添加表情联动",
    "表情候选与原软组织版本不一致", "缺少本轮表情联动对照页",
)


def _error(exc):
    if isinstance(exc, UsageError):
        return dict(message=str(exc), **exc.details)
    if isinstance(exc, FileExistsError):
        return dict(message="目标已存在，请选择新目录或文件")
    if isinstance(exc, FileNotFoundError):
        name = Path(exc.filename).name if exc.filename else ""
        if name == "project.json":
            return dict(message="找不到工程清单，请检查 --project。如需建模请显式运行 new")
        if name in {"face_landmarker.task", "head_v1.npz", "face_units_v1.npz"}:
            return dict(message="缺少本地资源 " + name + "，请运行 doctor 检查环境")
    if isinstance(exc, TimeoutError) and str(exc) == "外观渲染超时":
        return dict(message="外观渲染超时，请增加 --timeout 或减小 --resolution、--samples")
    if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
        return dict(message="操作超时，请用 status 查看中断记录")
    if isinstance(exc, OSError):
        return dict(message="文件操作失败，请检查路径及读写权限")
    if isinstance(exc, ImportError):
        return dict(message="无法加载依赖，请运行 doctor 检查独立环境")
    if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
        return dict(message="无法解析 JSON，请检查配置或清单是否为有效 UTF-8 JSON")
    # A library exception can contain paths, coordinates or a multi-line Blender log.
    # Return only exact known diagnostics or fixed categories.
    if isinstance(exc, ValueError):
        if "face_landmarker.task SHA-256" in str(exc):
            return dict(message="检测器 SHA-256 不符，请运行 doctor 核验")
        if str(exc) in {"Incompatible head, geometry, control fields or mapping", "Non-finite head data",
                        "Invalid head dimensions or surface correspondence"}:
            return dict(message="通用头模校验失败，请运行 doctor 核验")
        if "已改变或丢失，保留原件" in str(exc):
            return dict(message="已有版本文件已改变或丢失，已暂停操作并保留原件")
        first = str(exc).partition("。")[0]
        if first in _SAFE_NOTES:
            return dict(message=first)
        return dict(message="输入或工程校验失败，请检查来源文件、工程清单及所选版本")
    if isinstance(exc, RuntimeError):
        if str(exc).startswith("Blender appearance "):
            return dict(message="外观建场或重开渲染失败。请核对 Blender 版本及磁盘空间，显卡不可用可指定 --device cpu")
        if str(exc).startswith("Blender build 失败"):
            return dict(message="Blender 建场失败，请用 status 查看中断记录")
        if str(exc).startswith("Blender reopen 失败"):
            return dict(message="Blender 重开验证失败，请用 status 查看中断记录")
    return dict(message="操作未完成，请检查路径、输入或用 status 查看中断记录")


@contextmanager
def _quiet_libraries():
    """Reserve stdout for the result, including native libraries writing to fd 1/2."""
    with open(os.devnull, "w", encoding="utf8") as sink, ExitStack() as restore:
        for stream in (sys.stdout, sys.stderr):
            try:
                fd = stream.fileno()
                if fd not in (1, 2):
                    continue
                stream.flush()
                saved = os.dup(fd)
            except (OSError, ValueError, AttributeError):
                continue  # In-memory streams are handled by contextlib.
            restore.callback(os.close, saved)
            restore.callback(os.dup2, saved, fd)
            os.dup2(sink.fileno(), fd)
        with redirect_stdout(sink), redirect_stderr(sink):
            yield


def _run(args, argv):
    if args.verb in STORE_COMMANDS:
        return dict(ok=True, **_dispatch(args, None, None))
    lab, blender = _runtime(args)
    try:
        result = _restart(lab, argv)
    except RuntimeUnavailable as exc:
        if args.verb == "doctor":
            return _doctor(lab, blender, runtime_error=str(exc))
        raise
    if result is not None:
        return result
    if args.verb == "doctor":
        return _doctor(lab, blender)
    return dict(ok=True, **_dispatch(args, lab, blender))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        args = _parse(argv)
        with _quiet_libraries(), warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always",store.DecisionLogWarning)
            result = _run(args, argv)
            for note in notes:
                if isinstance(note.message, store.DecisionLogWarning):
                    result["warning"] = str(note.message)
    except Exception as exc:
        result = dict(ok=False, **_error(exc))
    token = os.getenv("_PORTRAIT_FIT_RESTART", "")
    if re.fullmatch(r"[a-f0-9]{32}", token):
        result["_handoff"] = token
        print()  # Separate this tagged result from any native startup messages.
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if result["ok"] else 1
