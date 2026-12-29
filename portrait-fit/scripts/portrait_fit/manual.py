"""Capture an explicitly saved working copy without modifying either source."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import detail, detail_guard, mimic, motion, soft, store, tissue_guard
from .head import load_head


def displacement(head, solution):
    """Only sparse, finite manual offsets on the exact topology are accepted."""
    delta=np.zeros_like(head.V)
    if solution.get("method")!="manual":
        return delta
    data=solution["manual"]
    ids=np.asarray(data["indices"])
    values=np.asarray(data["offsets"],float)
    if ids.shape==(0,) and not values.size:
        return delta
    if (ids.ndim!=1 or ids.dtype.kind not in "iu" or len(set(ids))!=len(ids)
            or not len(ids) or ids.min()<0 or ids.max()>=len(delta)
            or values.shape!=(len(ids),3) or not np.isfinite(values).all()):
        raise ValueError("手改层的索引或位移无效")
    delta[ids]=values
    return delta


def overlay(head, solution):
    if solution.get("method")=="manual" or "detail" in solution or "tissue" in solution:
        return replace(head,V=(head.V + detail.offset(head,solution) + soft.offset(head,solution)
                               + displacement(head,solution)))
    return head


def extract(base, edited, blender, *, timeout):
    """Use a disposable Blender reader and non-executable numeric exchange."""
    if not blender or not Path(blender).is_file():
        raise FileNotFoundError("手改读取需要 Blender")
    with tempfile.TemporaryDirectory(prefix="pf-edits-") as tmp:
        out=Path(tmp)/"edit.npz"
        script=Path(__file__).with_name("blender_edits.py")
        args=[str(blender),"--background","--factory-startup","--disable-autoexec",
              "--python-exit-code","1","--python",str(script),"--",str(base/"scene-data"),
              str(edited),str(out)]
        job=subprocess.run(args,capture_output=True,encoding="utf8",errors="replace",timeout=timeout)
        if job.returncode or not out.is_file():
            message=(job.stdout+job.stderr)[-1100:]
            raise ValueError("无法验证同一基底的中性手改。请检查编辑层、形态键、拓扑和表情。"+message)
        with np.load(out,allow_pickle=False) as data:
            return data["manual"],data["adjust"]


def capture(root, edited, blender, *, version=None, resolution=None, timeout=180., scene_fn=None):
    """Import only Edit coordinates and relative Shape values. Cameras stay fixed."""
    from . import workflow
    root=Path(root).resolve()
    base=store.version(root,version)
    edited=Path(edited).resolve()
    if (not edited.is_file() or edited.suffix.lower()!=".blend"
            or edited.is_relative_to(root/"versions") or edited.is_relative_to(root/"checks")):
        raise ValueError("请选择版本目录之外，用另存为创建的 Blender 工作副本")
    head=load_head()
    original=store.load(base/"solution.json")
    beta=workflow._load_beta(base,head)
    digest=store.digest(edited)
    delta, adjust=extract(base,edited,blender,timeout=timeout)
    if store.digest(edited)!=digest or store.version(root,base.name)!=base:
        raise ValueError("读取期间工作副本或原版本发生变化")
    if (delta.shape!=head.V.shape or not np.isfinite(delta).all() or adjust.shape!=beta.shape
            or not np.isfinite(adjust).all() or np.max(abs(adjust))>3.00001):
        raise ValueError("手改数据无效")
    if not np.any(adjust) and np.allclose(delta,displacement(head,original),atol=2.e-6,rtol=0.):
        raise ValueError("工作副本没有新的 Edit 或 Shape 修正")
    beta=beta+adjust
    vertices=head.deform(beta)+detail.offset(head,original)+soft.offset(head,original)+delta
    issues=head.surface_issues(vertices)
    if any(issues.values()):
        raise ValueError("中性修形出现翻面、眼睑塌陷或唇缘反转。已保留工作副本。")
    ids=np.where(np.any(delta!=0.,axis=1))[0]
    data=dict(indices=ids.tolist(), offsets=delta[ids].tolist(), source_sha256=digest,
              adjust=adjust.tolist(), parent=base.name, topology=head.fingerprint,
              lock="manual", camera_policy="unchanged_parent")
    result=deepcopy(original)
    result.pop("coarse",None)
    result.update(method="manual", manual=data,beta=beta.tolist(),
                  selection={"fallback":False,"reason":"explicit_edit"},
                  diagnostics=dict(geometry=issues, parent=base.name, pose="unchanged_parent"))
    # A transferred sculpture changes the surface under the per-photo actions.
    # If they no longer fit, keep the user's sculpture and the original camera.
    if any(view.get("pose") or view.get("motion") for view in result["views"]):
        current=overlay(head,result)
        skipped, skipped_motion=[], []
        for view in result["views"]:
            if view.get("pose") and not detail_guard.safe_step(
                    current,beta,mimic.offset(current,view),[view["expression"]]):
                skipped.append(view["index"])
                del view["pose"]
            if view.get("motion"):
                posed=replace(current,V=current.V+mimic.offset(current,view))
                if view["index"] in skipped or not tissue_guard.safe_step(
                        posed,beta,motion.offset(current,view),[view["expression"]]):
                    skipped_motion.append(view["index"])
                    del view["motion"]
        result["diagnostics"]["dropped_actions"]=skipped
        if "tissue" in result:
            result["diagnostics"]["dropped_motion"]=skipped_motion
    if "linkage" in result:
        # This depends on the retained Pose and Motion keys as well as Edit.
        from . import linkage
        linkage.after_edit(head, result)
    run=store.load(base/"run.json")
    rows=workflow._restore(root,store.load(base/"observations.json"))
    workflow._check_sources(rows,missing_allowed=True)
    return workflow._publish(root,rows,blender,base.name,old_fit=result,scene_fn=scene_fn,
                             resolution=resolution or run["resolution"],timeout=timeout,
                             credit=run.get("credit"),recommend=False)

