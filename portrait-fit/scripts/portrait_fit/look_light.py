"""Bounded, single-reference light study. No photographic colours are assigned to mesh vertices."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from portrait_fit import store


def estimate(colors):
    """Use median RGB ratios as limited lamp hints. Do not estimate physical illuminance."""
    if not ("left" in colors and "right" in colors):
        return None
    def ratio(part):
        values=np.asarray(colors[part]["rgb"],float)
        if values.shape!=(2,3) or not (np.isfinite(values).all() and values.min()>=0 and values.max()<=255):
            raise ValueError("无效的灯光取样")
        ref,face=values
        return np.log2((ref+8.)/(face+8.))
    left,right=ratio("left"),ratio("right")
    gain=.5*(left+right)
    mean=np.mean(gain)
    ev=np.clip(4.15*mean,-1.15,1.32)
    neutral=2.**ev
    tint=np.clip(2.**((gain-mean)*2.75),.78,1.27)
    slope=float(np.clip((np.mean(left)-np.mean(right))*3.05,-.89,.86))
    cap=max(0.,min(4.,2.**(np.mean(ratio("hair"))*1.98)-neutral)) if "hair" in colors else 0.
    return dict(ev=float(ev),tint=tint.tolist(),balance=slope,crown=float(cap))


def sample_frame(path,grid,size):
    """Read exactly the same cells for both renders. Never move the mask after adjustment."""
    import cv2
    from PIL import Image
    from .look_marks import shared_colors
    with Image.open(path) as im:
        if im.format!="PNG" or im.size!=(size,size):
            raise ValueError("试光图尺寸或格式有误")
        frame=np.asarray(im.convert("RGB"))
    patch=cv2.remap(frame,grid["uv"],None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(114,114,114))
    return shared_colors(grid["source"],patch,grid["source_mask"],grid["render_mask"])


def study(source, destination, diagnostics, anchor, grid, blender, device, deadline, size):
    """Use only a primary snapshot just written and rechecked by the appearance exporter."""
    from tempfile import TemporaryDirectory
    from . import look
    if (anchor.get("role")!="anchor" or not anchor["code"].startswith("P") or
            destination.exists() or destination.is_symlink()):
        raise ValueError("灯光对照只接受已复核的建模取色照和新目录")
    original=anchor["guides"].get("swatches",{})
    parameters=estimate(original)
    if not grid or parameters is None:
        return None
    if store.digest(source)!=diagnostics["model"]:
        raise ValueError("外观工程在试光前已经改变")
    config=dict(settings=parameters,source=str(source.resolve()),device=device,
                base=diagnostics["model"],appearance=diagnostics["appearance"],code=anchor["code"])
    with TemporaryDirectory(prefix=".lamps-",dir=destination.parent) as staging:
        area=Path(staging)
        out=area/"proof"
        out.mkdir()
        store.save(area/"intent.json",config)
        token=store.digest(area/"intent.json")
        look._run(blender,area,"light",token,deadline)
        rec=store.load(out/"verified.json")
        if (rec["intent"]!=token or rec["base"]!=diagnostics["model"] or
                rec["geometry_before"]!=rec["geometry_after"] or
                store.digest(out/"light.blend")!=rec["model"] or
                store.digest(out/"light.png")!=rec["image"] or store.digest(source)!=rec["base"]):
            raise ValueError("第二套灯光核对失败")
        values=sample_frame(out/"light.png",grid,size)
        if any(k not in values or values[k]["rgb"][0]!=v["rgb"][0] or values[k]["n"]!=v["n"]
               for k,v in original.items()):
            raise ValueError("两套光照使用了不同的取样位置")
        info=dict(parameters=parameters,values={k:values[k] for k in original},code=anchor["code"],
                  receipt=store.digest(out/"verified.json"),linked=rec["linked"])
        store.save(out/"study.json",info)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        out.rename(destination)
    return info


def geometry(sc):
    """Fingerprint posed control points, strands, packed maps and the active camera, in scene units."""
    import bpy
    head=sc.objects[sc["head"]]
    mod=head.modifiers[0]
    sub=mod.show_viewport
    mod.show_viewport=False
    bpy.context.view_layer.update()
    graph=bpy.context.evaluated_depsgraph_get()
    total=sha256()
    camera=sc.camera
    def add(x):
        total.update(np.asarray(x,dtype="<f4").tobytes())
    add(camera.matrix_world)
    add([camera.data.lens,camera.data.sensor_width,camera.data.shift_x,camera.data.shift_y,
         sc.render.resolution_x,sc.render.resolution_y,sc.render.resolution_percentage])
    for obj in sorted(sc.objects,key=lambda o:o.name):
        if obj.type not in ("MESH","CURVES"):
            continue
        total.update(obj.name.encode("utf8"))
        add(obj.matrix_world)
        if obj.type=="CURVES":
            attr=obj.data.attributes["position"].data
            points=np.empty(len(attr)*3,"f")
            attr.foreach_get("vector",points)
            radii=np.empty(len(obj.data.attributes["radius"].data),"f")
            obj.data.attributes["radius"].data.foreach_get("value",radii)
            add(radii)
        else:
            data=obj.evaluated_get(graph).data if obj==head else obj.data
            points=np.empty(len(data.vertices)*3,"f")
            data.vertices.foreach_get("co",points)
        add(points)
        for mat in obj.data.materials:
            if mat is not None:total.update(mat.name.encode("utf8"))
    for image in sorted(bpy.data.images,key=lambda im:im.name):
        if image.packed_file:total.update(image.packed_file.data)
    mod.show_viewport=sub
    bpy.context.view_layer.update()
    return total.hexdigest()


def rig(sc, estimate):
    import bpy
    linked=False
    group = next(k for k in sc.collection.children if k.name.startswith("09 · "))
    base=2.**estimate["ev"]
    bias=estimate["balance"]
    tint=np.array(estimate["tint"])
    for o in list(group.objects):
        weight=base
        if o.name.startswith("主光"):
            weight*=2.**(bias*.85)
        elif o.name.startswith("补光"):
            weight*=2.**(-bias*1.18)
        elif o.name.startswith("轮廓光"):
            weight=base**.65
        elif o.name.startswith("眼神光"):
            weight=base**.25
        else:weight=base**.71
        tone=np.asarray(o.data.color)*tint
        o.data.energy*=float(weight*np.max(tone))
        o.data.color=tone/np.max(tone)
    extra=estimate["crown"]
    if extra>.08:
        light = bpy.data.lights.new("发顶反光", "AREA")
        light.energy, light.size, light.shape = 4380.*extra, 26., "DISK"
        card = bpy.data.objects.new("发顶反光", light)
        group.objects.link(card)
        card.location = (-5.,-22.,27.)
        card.rotation_euler = (-card.location).to_track_quat("-Z", "Y").to_euler()
        if hasattr(card,"light_linking") and hasattr(card.light_linking,"receiver_collection"):
            card.light_linking.receiver_collection=bpy.data.collections[sc["hair"]]
            linked=True
        else:
            # Never let an unsupported hair-only lamp spill onto skin.
            light.energy=0.
    return linked


def render(work, token):
    import bpy
    from portrait_fit import blender_look
    config=work/"intent.json"
    if store.digest(config)!=token:
        raise ValueError("试光参数已变更")
    info=store.load(config)
    src=Path(info["source"])
    dest=work/"proof"
    if store.digest(src)!=info["base"] or any(dest.iterdir()):
        raise ValueError("试光源文件或目标有变化")
    bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False)
    sc=next(s for s in bpy.data.scenes if s.get("look_id")==info["code"])
    if sc["look_sha256"]!=info["appearance"]:
        raise ValueError("试光源与导出记录不匹配")
    bpy.context.window.scene=sc
    first=geometry(sc)
    # Work only in the independent background process, with one camera setup.
    for other in list(bpy.data.scenes):
        if other!=sc:
            bpy.data.scenes.remove(other)
    linked=rig(sc,info["settings"])
    sc.name=info["code"]+" · 试光对照"
    sc["说明"]="只有灯光有变动。双颊和可见头发用于参考亮暗。原版保留在 look.blend。"
    sc["灯光记录"]=token
    bpy.context.view_layer.update()
    path=dest/"light.blend"
    result=bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True,relative_remap=False)
    if "FINISHED" not in result:
        raise RuntimeError("试光副本未保存")
    sha=store.digest(path)
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    sc=bpy.context.scene
    second=geometry(sc)
    if (first!=second or len(bpy.data.scenes)!=1 or sc["灯光记录"]!=token or
            sum(bool(i.packed_file) for i in bpy.data.images)!=2):
        raise ValueError("试光复核未通过")
    if linked and not any(o.type=="LIGHT" and o.name.startswith("发顶反光") and
                          o.light_linking.receiver_collection==bpy.data.collections[sc["hair"]]
                          for o in sc.objects):
        raise ValueError("发顶灯未与头发集合正确关联")
    backend=blender_look.device(info["device"])
    sc.cycles.device="GPU" if backend!="CPU" else "CPU"
    image=blender_look._render(sc,"light",dest)
    store.save(dest/"verified.json",dict(intent=token,model=sha,image=image,backend=backend,
               geometry_before=first,geometry_after=second,base=info["base"],linked=linked,
               code=info["code"],settings=info["settings"]))


if __name__=="__main__":
    op,folder,signature=sys.argv[sys.argv.index("--")+1:]
    if op!="light":
        raise ValueError("Unknown lamp request")
    render(Path(folder).resolve(),signature)
