"""Export an optional, verified appearance study. Never write to the version store."""
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from PIL import Image

from . import look_input, look_marks, look_sample, store, workflow

TEMPLATE = Path(__file__).resolve().parents[2]/"assets"/"look.html"
BAD_PATH = "外观导出需要工程和 Skill 之外尚不存在的独立目录"
BAD_SETTINGS = "外观设置超限，请检查分辨率、采样、发缝、睫毛或胡茬"


def validate(output, root, resolution, samples, stubble, part, lashes, device, timeout):
    if (output.exists() or output.is_symlink() or output == root or output.is_relative_to(root)
            or output.is_relative_to(TEMPLATE.parent.parent)):
        raise ValueError(BAD_PATH)
    if (not isinstance(resolution, int) or not 256 <= resolution <= 3072 or
            not isinstance(samples, int) or not 4 <= samples <= 512 or
            not 0 <= stubble <= 1 or (part is not None and not -3. <= part <= 3.) or
            (lashes is not None and not .4 <= lashes <= 1.6) or device not in {"auto", "cpu"} or
            not math.isfinite(timeout) or timeout <= 0):
        raise ValueError(BAD_SETTINGS)


def _token(work):
    return sha256((store.digest(work/"params.json")+store.digest(work/"maps.npz")).encode()).hexdigest()


def _run(blender, work, step, token, deadline, *extra):
    script = Path(__file__).resolve().with_name("look_light.py" if step=="light" else "blender_look.py")
    cmd = [str(blender), "--background", "--factory-startup", "--disable-autoexec", "-noaudio",
           "--python-exit-code", "1", "--python", str(script), "--", step, str(work), token, *extra]
    try:
        proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace",
                              timeout=max(.05, deadline-monotonic()))
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("外观渲染超时") from exc
    if proc.returncode:
        raise RuntimeError("Blender appearance "+step+" failed\n"+(proc.stdout+proc.stderr)[-1700:])


def _verify(work, token, model, public):
    out = work/"result"
    report = store.load(out/"verified.json")
    keys, renders = set(), set()
    for v in public["views"]:
        keys.add(v["code"])
        renders.update(Path(name).stem for name in v["images"].values())
        if "base" in v["images"]:
            keys.add("base_"+v["code"])
    if (_token(work) != token or token != report.get("appearance")
            or report.get("model") != model or store.digest(out/"look.blend") != model
            or set(report.get("checks", {})) != keys or set(report.get("renders", {})) != renders
            or report.get("packed") != 2):
        raise ValueError("外观导出与复核文件不一致")
    for rec in report["checks"].values():
        if not (0 <= rec["delta_cm"] < 5.e-5 and 0 <= rec["pixel_error"] < .025):
            raise ValueError("外观导出与复核文件不一致")
    for key in sorted(renders):
        path = out/(key+".png")
        if not path.is_file() or store.digest(path) != report["renders"][key]:
            raise ValueError("外观导出与复核文件不一致")
        with Image.open(path) as im:
            if im.format != "PNG" or im.size != (public["resolution"],)*2:
                raise ValueError("渲染尺寸无效")
            im.verify()
    return report


def compare_anchor(directory, anchor, row, model, style):
    """Never send originals to Blender or sample colours from a check view."""
    if anchor["role"]!="anchor" or not anchor["code"].startswith("P") or row["sha256"]!=anchor["source_sha256"]:
        raise ValueError("外观比色只能使用本版取色照")
    sam, patch, _ = look_sample.measure(row, model)
    if sam.masks is None:
        return
    grid = {}
    guides = anchor["guides"] if style!="none" else {}
    with Image.open(directory/(anchor["code"]+"-full.png")) as still:
        look_marks.rendered_hair(np.asarray(still.convert("RGB")), row, anchor["crop"],
                                 model, guides, reference=(patch,sam.masks),sampling=grid)
    if style=="none":
        anchor["guides"]["swatches"]={k:v for k,v in guides.get("swatches",{}).items() if k!="hair"}
    return grid


def page(path, entries):
    encoded = json.dumps(entries, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = TEMPLATE.read_text(encoding="utf8")
    if template.count("__DATA__") != 1:
        raise ValueError("外观模板不兼容")
    path.write_text(template.replace("__DATA__", encoded.replace("<", "\\u003c")), encoding="utf8")


def create(root, output, blender, lab, *, version=None, anchor=None, views=None, check_id=None,
           style="auto", part=None, stubble=0., lashes=None, beard="auto", resolution=896, samples=32,
           device="auto", timeout=1800., light_study=False):
    if Path(output).is_symlink():
        raise ValueError(BAD_PATH)
    root, output = Path(root).resolve(), Path(output).resolve()
    validate(output, root, resolution, samples, stubble, part, lashes, device, timeout)
    folder = store.version(root, version)
    deadline = monotonic()+timeout
    model = Path(lab)/"assets"/look_sample.MODEL
    meta, maps, public, originals, proof = look_input.prepare(
        root, folder, output, model, anchor=anchor, views=views, check_id=check_id, style=style,
        part=part, stubble=stubble, lashes=lashes, beard=beard, resolution=resolution, samples=samples, device=device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".look-", dir=output.parent) as staging:
        work = Path(staging)
        out = work/"result"
        out.mkdir()
        store.save(work/"params.json", meta)
        np.savez(work/"maps.npz", **maps)
        token = _token(work)
        _run(blender, work, "build", token, deadline)
        model_hash = store.digest(out/"look.blend")
        _run(blender, work, "reopen", token, deadline, model_hash)
        report = _verify(work, token, model_hash, public)
        anchor_view = public["views"][0]
        grid = None
        if public["segmented"]:
            grid = compare_anchor(out, anchor_view, originals[0], model, public["hair"]["style"])
        if light_study:
            from . import look_light
            info = None
            public["light_notice"] = "取色照两颊共同可见区域不足或未加载分割模型，保留统一棚灯"
            if grid:
                try:
                    info = look_light.study(out/"look.blend",out/"lighting",report,anchor_view,grid,
                                            blender,device,deadline,resolution)
                except (RuntimeError,TimeoutError,OSError,ValueError) as exc:
                    public["light_notice"] = "试光未完成，保留统一棚灯。"+type(exc).__name__
            if info:
                public["study"] = info
                anchor_view["light"] = "lighting/light.png"
                public["light_blend"] = "lighting/light.blend"
                public.pop("light_notice")
            if store.digest(out/"look.blend")!=model_hash:
                raise ValueError("外观工程在试光期间已变更")
        public.update(blend="look.blend", report="verified.json", verified=report["checks"],
                      packed=report["packed"], blender=report["blender"], backend=report["backend"])
        store.save(out/"appearance.json", public)
        page(out/"index.html", [public])
        workflow._check_sources(originals)
        if (store.version(root, folder.name) != folder or
                any(store.digest(path) != expected for path,expected in proof.items())):
            raise ValueError("外观制作期间来源版本或检查记录已变更")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        out.rename(output)
    return dict(message="已生成独立外观工程与分层对照", version=folder.name, anchor=meta["anchor"],
                views=[v["code"] for v in public["views"]], style=meta["hair"]["style"],
                segmented=meta["segmented"], model=str(output/"look.blend"),
                review=str(output/"index.html"), backend=report["backend"],
                light_model=str(output/public["light_blend"]) if public.get("study") else None,
                light_notice=public.get("light_notice"), stills=len(report["renders"])+int("study" in public))
