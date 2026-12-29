"""Write a local HTML comparison with independent camera renders and metrics."""
from pathlib import Path
from urllib.parse import quote
import json
import os
import numpy as np

from .camera import intrinsics, project
from .evidence import ALIGN_ROLES, CHECK_ROLES, coverage, projected, review_view
from .head import load_head
from .raster import in_crop, render
from .store import digest, save
from .strategy import comparison

SKIN = Path(__file__).resolve().parents[2] / "assets" / "review.html"


def _reference(folder, row):
    # Only a local link. No photo bytes, EXIF, or model coefficients enter HTML.
    raw = str(row.get("path") or "")
    if raw.startswith(("//", "\\\\")) or not row.get("sha256"):
        return None
    try:
        path = Path(raw).resolve()
        if not path.is_file() or digest(path) != row["sha256"]:
            return None
        try:
            return quote(Path(os.path.relpath(path, folder.resolve())).as_posix(),safe="/")
        except ValueError:  # Different Windows drives
            return path.as_uri()
    except OSError:
        return None


def _frame(head, beta, view):
    vertices = head.deform(beta, view["expression"])
    uv = project(vertices[vertices[:,1]>-11.7],view["K"],view["R"],view["t"])
    center = (uv.max(axis=0)+uv.min(axis=0))/2+.5
    side = float(max(np.ptp(uv,axis=0)) * 1.075)
    return [float(center[0] - side/2), float(center[1] - .48*side), side]


def _markers(head, row, beta, view, crop, ids):
    uv, ok = projected(head,row,beta,view)
    use = ok & np.isin(head.ids, ids)
    ref = in_crop(np.asarray(row["xy"])[head.ids[use]],crop,600)+.5
    mesh = in_crop(uv[use],crop,600)+.5
    return np.round(np.column_stack([ref,mesh]),2).tolist()


def _validated(head, views, check):
    by_index = {}
    allowed = set(head.ids[np.isin(head.roles,ALIGN_ROLES)].tolist())
    for v in views:
        if check and (not v.get("used_ids") or set(v["used_ids"])-allowed):
            raise ValueError("检查时估姿点与评分点必须分开")
        if v["index"] in by_index:
            raise ValueError("每张照片只能有一个机位")
        by_index[v["index"]] = v
    return by_index


def neutral_evidence(items,reports):
    """Broad view support only. Neither subject identity nor depth is inferred."""
    angles = {"right-90":-90, "right-45":-45, "front":0, "left-45":45, "left-90":90}
    cards = []
    for item in items:
        yaw = angles.get(Path(item["path"]).stem)
        matches = [r["id"] for r in reports if yaw is not None and abs(r["yaw"]-yaw)<=17.]
        cards.append({**item, "yaw":yaw, "support":matches})
    return cards


def write_review(folder, title, rows, beta, views, reference_beta, reference_views, *,
                 check=False, kinds=None, head=None, neutral=(), base_label="通用底模",
                 skipped=None, credit=None, guide=None, coarse=None, method="joint", reference_head=None,
                 detail=None,before_detail=None,tissue=None,before_tissue=None):
    """All reference paths must be resolved against the project by the caller."""
    folder = Path(folder)
    h = head if head is not None else load_head()
    current = _validated(h, views, check)
    original = _validated(h, reference_views, check)
    folder.mkdir(exist_ok=True,parents=True)
    skipped = {s["index"]:s["reason"] for s in (skipped or [])}
    cards, reports, excluded = [], [], []
    frames = []
    size = 800 if detail is not None else 640
    pairs = {}
    if coarse and coarse["converged"]:
        matches = comparison(h,rows,coarse,dict(beta=beta,views=views),check=check,reference_head=reference_head)
        pairs = {m["index"]:m["all"] for m in matches}
        save(folder/"macro.json",matches)
    for j, row in enumerate(rows):
        code = f"P{j+1:02d}"
        name = Path(row["path"]).name
        if row["status"] != "ok" or j not in current or j not in original:
            excluded.append(dict(id=code, name=name, reason=row.get("reason") or
                                 skipped.get(j, "alignment_incomplete")))
            continue
        view, base = current[j], original[j]
        score = review_view(h, row, reference_beta, base, beta, view, check=check,reference_head=reference_head)
        ref = _reference(folder, row)
        kind = (kinds[j] if kinds else "unverified") if check else "development"
        score.update(index=j,id=code,name=name,source=row.get("source","detector"),macro=pairs.get(j),
                     kind=kind,reference_ok=bool(ref))
        reports.append(score)
        crop = _frame(h, beta, view)
        frames.append((view,crop))
        mesh_name = f"view-{j+1:03d}.png"
        before_name = f"base-{j+1:03d}.png"
        (folder/mesh_name).write_bytes(render(h,beta,view,crop,size))
        # The geometric A/B keeps the fitted camera, lighting and expression.
        # Independent evaluation instead gets each model's own restricted camera.
        before = base if check else view
        (folder/before_name).write_bytes(render(reference_head or h,reference_beta,before,crop,size))
        marks = _markers(h, row, beta, view, crop, score["all"]["common_ids"])
        denom = crop[2]
        photo = [-100*crop[0]/denom,-100*crop[1]/denom,
                 100*row["width"]/denom,100*row["height"]/denom]
        cards.append(dict(photo=photo,mirror=bool(row["transform"].get("mirror")),
                          ref=ref,mesh=mesh_name,base=before_name,markers=marks))
    brow_sources = 0
    if guide is not None and not check:
        portrait = dict(K=intrinsics(800,800,1870), R=np.diag([1.,-1.,-1.]),
                        t=[0.,-1.7,74.], expression=np.zeros(len(h.dE)))
        for name, layer in (("features",guide), ("neutral-front",None)):
            (folder/(name+".png")).write_bytes(render(h,beta,portrait,[0.,0.,800.],800,brows=layer))
        brow_sources = int(guide["views"])
    summary = dict(title=title, check=check, base_label=base_label, views=reports, skipped=excluded,
                   coverage=coverage(reports), count=len(rows), score_roles=list(CHECK_ROLES) if check else [],
                   neutral=neutral_evidence(neutral,reports), credit=credit, brow_sources=brow_sources, method=method)
    if detail is not None and not check:
        from .likeness import write
        summary["likeness"] = write(folder,title,detail,cards,frames,before_detail,h,beta,guide,size)
    if tissue is not None and not check and method!="manual":
        from .tissue_review import write as write_tissue
        summary["tissue"] = write_tissue(folder,title,tissue,cards,frames,before_tissue,h,
                                         beta,guide,size,credit=credit)
    save(folder/"metrics.json", summary)
    payload = json.dumps(dict(summary=summary, cards=cards),ensure_ascii=False,
                         allow_nan=False,separators=(",",":"))
    safe = payload.replace("&","\\u0026").replace("<","\\u003c").replace(">","\\u003e")
    page = SKIN.read_text(encoding="utf-8").replace("__PORTRAIT_DATA__",safe)
    (folder/"index.html").write_text(page,encoding="utf8")
    return summary

