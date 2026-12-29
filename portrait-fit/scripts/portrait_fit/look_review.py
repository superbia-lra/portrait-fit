"""Rebuild a look review from checked originals and stills without rendering or opening a .blend."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
from urllib.parse import quote

from PIL import Image

from . import look, look_input, look_marks, manual, review, store, workflow

ERROR = "外观文件、机位或所选版本记录不一致，请核对原有目录"
MISSING = object()
PAIR_ERROR = "两份外观需要来自同一头模版本，且至少有一个相同的原照机位"


def _local(item):
    path = Path(item)
    if str(path).replace("\\","/").startswith("//") or path.is_symlink():
        raise ValueError(ERROR)
    return path.resolve()


def _url(path, out):
    try:
        return quote(Path(os.path.relpath(path,out)).as_posix(),safe="/")
    except ValueError:
        return path.as_uri()


def _file(folder, name, proof, expected=MISSING):
    item = store._inside(folder,name)
    if item != folder/name or not item.is_file():
        raise ValueError(ERROR)
    proof[item] = store.digest(item)
    if expected is not MISSING and proof[item] != expected:
        raise ValueError(ERROR)
    return item


def _lighting(directory, out, original, report, data, proof):
    """Validate the optional single-camera study, never follow stored URLs."""
    from .look_light import estimate
    if "study" not in original:
        if any("light" in v for v in original["views"]) or "light_blend" in original:
            raise ValueError(ERROR)
        if isinstance(original.get("light_notice"),str):
            data["light_notice"]=original["light_notice"]
        return
    anchor=data["views"][0]
    if (original["views"][0].get("light")!="lighting/light.png" or
            original.get("light_blend")!="lighting/light.blend" or
            any("light" in v for v in original["views"][1:]) or
            anchor["role"]!="anchor" or not data["segmented"]):
        raise ValueError(ERROR)
    study=store.load(_file(directory,"lighting/study.json",proof))
    if original["study"]!=study:
        raise ValueError(ERROR)
    rec=store.load(_file(directory,"lighting/verified.json",proof,study["receipt"]))
    colors=anchor["guides"].get("swatches",{})
    params=estimate(colors)
    if (not params or study["code"]!=rec["code"] or study["code"]!=anchor["code"] or
            rec["base"]!=report["model"] or rec["geometry_before"]!=rec["geometry_after"] or
            not rec["geometry_before"] or rec["linked"]!=study["linked"] or
            rec["settings"]!=study["parameters"] or set(study["values"])!=set(colors)):
        raise ValueError(ERROR)
    import numpy as np
    for key,expected in params.items():
        actual=rec["settings"][key]
        if np.shape(actual)!=np.shape(expected) or not np.allclose(actual,expected,atol=1.e-10,rtol=1.e-10):
            raise ValueError(ERROR)
    for key,first in colors.items():
        other=study["values"][key]
        if (other["n"]!=first["n"] or other["rgb"][0]!=first["rgb"][0] or
                len(other["rgb"])!=2 or len(other["rgb"][1])!=3 or
                not all(type(x) is int and 0<=x<=255 for x in other["rgb"][1])):
            raise ValueError(ERROR)
    model=_file(directory,"lighting/light.blend",proof,rec["model"])
    picture=_file(directory,"lighting/light.png",proof,rec["image"])
    with Image.open(picture) as im:
        if im.format!="PNG" or im.size!=(data["resolution"],)*2:
            raise ValueError(ERROR)
        im.verify()
    data.update(study=study,light_blend=_url(model,out))
    anchor["light"]=_url(picture,out)


def _record(path, root, version, out, proof, model_path=None):
    directory = _local(path)
    original = store.load(_file(directory,"appearance.json",proof))
    report = store.load(_file(directory,"verified.json",proof))
    if (original["schema"]!="portrait-look-1" or not original["views"] or
            (version is not None and original["version"]!=version) or
            original["verified"]!=report["checks"] or original["packed"]!=report["packed"] or
            not isinstance(original["version"],str) or not original["version"] or
            original["resolution"] not in range(256,3073) or
            report["packed"]!=2 or original["anchor"]!=original["views"][0]["code"]):
        raise ValueError(ERROR)
    folder = store.version(root,original["version"])
    _file(folder,"run.json",proof,original["run"])
    head = look_input.load_head()
    beta = workflow._load_beta(folder,head)
    solution = store.load(folder/"solution.json")
    posed_head = manual.overlay(head,solution)
    sources = look_input._sources(solution["views"], look_input._rows(root,folder))
    if original["check_id"] is not None:
        sources.extend(look_input._checked(root,folder,original["check_id"],head,solution,proof))
    choices = {s.code:s for s in sources}
    model = _file(directory,"look.blend",proof,report["model"])
    fields = ("version","run","anchor","views","check_id","resolution","samples","verified",
              "segmented","hair","color","iris_observed","brow_source","measured","anchor_yaw",
              "automatic","backend","blender")
    data = {k:original[k] for k in fields}
    data.update(views=[],blend=_url(model,out),original=_url(folder/"head.blend",out),
                report=_url(directory/"verified.json",out))
    keys,frames = set(),set()
    for i,old in enumerate(original["views"]):
        code = old["code"]
        if code in keys or code not in choices:
            raise ValueError(ERROR)
        src = choices[code]
        row = src.row
        role = "anchor" if i==0 else ("check" if code.startswith("C") else "fit")
        if (role!=old["role"] or role=="anchor" and not code.startswith("P") or
                row["sha256"]!=old["source_sha256"] or
                bool(row.get("transform",{}).get("mirror"))!=old["mirror"] or
                (row["width"],row["height"])!=(old["width"],old["height"]) or
                old["crop"] != look_input.frame(src.view,data["resolution"])[1]):
            raise ValueError(ERROR)
        # Reconstruct the displayed measurements from the archived pose. Never
        # present stale markers after an edit to a local comparison record.
        if old["focus"]!=look_input.focus(row,old["crop"]) or old["yaw"]!=src.view.get("yaw",0.):
            raise ValueError(ERROR)
        guides=old["guides"]
        for linked in (True,False):
            field="lines" if linked else "base"
            if not linked and "base_"+code not in report["checks"]:
                if field in guides:
                    raise ValueError(ERROR)
                continue
            pos=look_input._posed(posed_head,beta,src.view,linked=linked)
            expected=look_marks.traces(posed_head,pos,src.view,row,old["crop"])
            if (guides.get(field)!=expected["lines"] or
                    linked and guides.get("distances")!=expected["distances"]):
                raise ValueError(ERROR)
        if i and {"hair","fringe_level","render_hair","fringe_delta_px","fringe_tol_px","swatches"}&guides.keys():
            raise ValueError(ERROR)
        source = review._reference(out,row)
        if not source:
            raise ValueError("原照已移动、被替换或无法核对")
        proof[Path(row["path"]).resolve()] = row["sha256"]
        names = {"clay","skin","full"}
        if i==0:
            names.update(("left","right"))
        if "base_"+code in report["checks"]:
            names.add("base")
            keys.add("base_"+code)
        if set(old["images"])!=names:
            raise ValueError(ERROR)
        keys.add(code)
        v = {k:old[k] for k in ("code","role","crop","focus","width","height","yaw","mirror","guides","source_sha256")}
        v.update(source=source,images={})
        for name in sorted(names):
            key = code+"-"+name
            if old["images"][name]!=key+".png":
                raise ValueError(ERROR)
            f = _file(directory,key+".png",proof,report["renders"][key])
            with Image.open(f) as im:
                if im.format!="PNG" or im.size!=(data["resolution"],)*2:
                    raise ValueError(ERROR)
                im.verify()
            frames.add(key)
            v["images"][name] = _url(f,out)
        data["views"].append(v)
    if set(report["checks"])!=keys or set(report["renders"])!=frames:
        raise ValueError(ERROR)
    for check in report["checks"].values():
        if (check["vertices"]!=len(head.V) or not 0 <= check["delta_cm"] < 5.e-5
                or not 0 <= check["pixel_error"] < .025):
            raise ValueError(ERROR)
    _lighting(directory,out,original,report,data,proof)
    if (model_path is not None and data["segmented"] and
            "swatches" not in data["views"][0]["guides"] and Path(model_path).is_file()):
        look.compare_anchor(directory,data["views"][0],choices[data["anchor"]].row,model_path,data["hair"]["style"])
    return data


def pair(current, before):
    """Only match identical shots with the same static source and frozen geometry."""
    if (current["run"],current["version"]) != (before["run"],before["version"]):
        raise ValueError(PAIR_ERROR)
    previous={v["code"]:v for v in before["views"]}
    shared=0
    for item in current["views"]:
        old=previous.get(item["code"])
        if not old or item["role"]=="check" and current["check_id"]!=before["check_id"]:
            continue
        if any(item[k]!=old[k] for k in ("source_sha256","width","height","mirror","crop")):
            raise ValueError(PAIR_ERROR)
        item["previous"]=old["images"]["full"]
        item["previous_hair"]=old["guides"].get("render_hair",[])
        shared+=1
    if not shared:
        raise ValueError(PAIR_ERROR)
    current.update(previous_blend=before["blend"],previous_anchor=before["anchor"],
                   previous_style=before["hair"]["style"])
    return shared


def rebuild(root, source, output, *, before=None, version=None, model_path=None):
    root, out = _local(root), _local(output)
    locations = [_local(source)]+([_local(before)] if before is not None else [])
    if len(set(locations))!=len(locations):
        raise ValueError("请选择两个不同的外观目录")
    if any(out.is_relative_to(folder) for folder in locations):
        raise ValueError(look.BAD_PATH)
    look.validate(out,root,896,32,0.,None,None,"cpu",1.)
    proof = {}
    current = _record(source,root,version,out,proof,model_path)
    pairs=0
    if before is not None:
        older = _record(before,root,version,out,proof)
        pairs = pair(current,older)
        current["start_previous"]=True
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".look-check-",dir=out.parent) as stage:
        target=Path(stage)/"result"
        target.mkdir()
        look.page(target/"index.html",[current])
        if any(store.digest(f)!=value for f,value in proof.items()):
            raise ValueError(ERROR)
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        target.rename(out)
    return dict(message="已核对原件和已存渲染，另存对照页",version=current["version"],paired=pairs,
                views=[v["code"] for v in current["views"]],review=str(out/"index.html"))
