"""Background authoring and independent verification of the appearance companion."""
from hashlib import sha256
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bpy
import numpy as np

from portrait_fit import blender_fibers as fib, blender_studio as studio
from portrait_fit import blender_scene, look_shader, store
from portrait_fit.blender_camera import configure_camera


def require(condition, message):
    if not condition:
        raise ValueError(message)


def device(wanted):
    if wanted == "auto":
        pref = bpy.context.preferences.addons["cycles"].preferences
        for name in ["OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"]:
            try:
                pref.compute_device_type = name
                pref.refresh_devices()
                if any(dev.type == name for dev in pref.devices):
                    for dev in pref.devices:
                        dev.use = dev.type == name
                    return name
            except (AttributeError, TypeError, RuntimeError):
                continue
    return "CPU"


def _studio(sc):
    group = fib.collection(sc, "09 · 统一人像光")
    world = studio.studio(group)
    for o in group.objects:
        o.data.energy *= .99
        if o.name.startswith("主光"):
            o.data.size = 43.
            o.visible_glossy = False
        elif o.name.startswith("补光"):
            o.data.energy *= 1.9
            o.data.color = 1., .975, .954
            o.visible_glossy = False
        elif o.name.startswith("轮廓光"):
            o.data.energy *= .49
        elif o.name.startswith("眼神光"):
            o.data.size = 9.1
            o.data.energy = 2350.
            o.location = (-8., -37., 7.)
            o.rotation_euler = (-o.location).to_track_quat("-Z","Y").to_euler()
    # Keep a very soft specular return on skin, separate from the small corneal glint.
    light = bpy.data.lights.new("柔和高光", "AREA")
    light.energy, light.size, light.shape = 9350., 23., "DISK"
    card = bpy.data.objects.new("柔和高光", light)
    group.objects.link(card)
    card.location = (-26.,-45.,33.)
    card.rotation_euler = (-card.location).to_track_quat("-Z", "Y").to_euler()
    card.visible_diffuse = False
    side = card.copy()
    side.data = card.data.copy()
    side.location = (38.,-39.,15.)
    side.rotation_euler = (-side.location).to_track_quat("-Z","Y").to_euler()
    side.data.energy, side.data.size = 4240., 28.
    group.objects.link(side)
    return world, group


def _prototype(geo, mat):
    eyes = bpy.data.collections.new("原型 · 眼球")
    studio.eyes(eyes, geo["eye_centers"], float(geo["eye_radius"]))
    for eye in eyes.objects:
        mesh = eye.data
        mesh.polygons.foreach_set("material_index", np.zeros(len(mesh.polygons), np.int32))
        mesh.materials.clear()
        mesh.materials.append(mat)
    return eyes


def _scenes(meta):
    for v in meta["views"]:
        yield v["code"], v
        if "linkage" in v:
            base = v.copy()
            del base["linkage"]
            yield "base_"+v["code"], base


def _one(sc, meta, geo, name, v, objects):
    world, eyes, skin, hair = objects
    base = name.startswith("base_")
    code = v["code"]
    sc.name = code + (" · 关闭表情联动" if base else " · 外观")
    sc["look_id"], sc["version"], sc["hair"] = name, meta["version"], hair.name
    sc["说明"] = "F12 查看当前静帧。顶部切换照片机位。发型、眉睫、胡茬、上牙弓、展示领可单独隐藏。"
    sc["形变"] = "独立展示快照。毛发与牙齿按此处的静态表情定位，手调表情后需重新对齐。"
    studio.setup_render(sc, world, meta["resolution"])
    sc.cycles.samples = meta["samples"]
    sc.cycles.adaptive_threshold = .032
    sc.cycles.seed = 123
    sc.cycles.max_bounces = 4
    sc.view_settings.exposure = .27
    group = fib.collection(sc, name+" · 眼球")
    studio.snapshot_eyes(group, eyes, name, v["gaze"])
    sc["eyes"] = group.name
    head = blender_scene._head(sc, geo, meta, skin, v)
    look_shader.bind(head, geo, skin, meta["anchor"], code)
    sub = head.modifiers.new("细分 · 仅展示", "SUBSURF")
    sub.levels, sub.render_levels = 1, 2
    pos = geo["pos_"+name]
    beard = tuple(geo["beard_"+k] for k in ("roots","bary","parts","limit")) if "beard_roots" in geo else None
    features = fib.features(sc, pos, geo["F"], meta, geo.get("brow_"+name), name, beard)
    for tag, g in zip(["brows", "lashes", "beard"], features):
        sc[tag] = g.name
    teeth = fib.teeth(sc, pos, meta, name)
    sc["teeth"] = teeth.name if teeth else ""
    sc.view_layers[0].objects.active = head
    obj = studio.camera(sc, name+" · 原照机位")
    configure_camera(sc, obj, **{k:v[k] for k in ["width","height","K","R","t"]})
    if name == meta["anchor"]:
        for key, angle in [("left", -48.), ("right", 48.)]:
            cam = studio.neutral_camera(sc, name+" · "+key, angle)
            cam.location.z = .15
            cam.data.lens = 107.
            sc[key] = cam.name


def build(output, geo, meta, ticket):
    path = output/"look.blend"
    require(not path.exists(), "Destination exists")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    first = bpy.context.scene
    world, lights = _studio(first)
    objects = [lights, fib.scalp_hair(first, geo["grid"], meta["hair"]), fib.collar(first)]
    eyes = _prototype(geo, look_shader.iris(meta["iris"]))
    skin = look_shader.skin(meta["color"], geo)
    for i, (name, view) in enumerate(_scenes(meta)):
        sc = first if i == 0 else bpy.data.scenes.new(name)
        if i:
            for group in objects:
                sc.collection.children.link(group)
        sc["look_sha256"] = ticket
        _one(sc, meta, geo, name, view, (world, eyes, skin, objects[1]))
    bpy.context.window.scene = first
    bpy.context.view_layer.update()
    bpy.context.view_layer.objects.active = first.objects[first["head"]]
    studio.viewport()
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.region_3d.view_perspective = "CAMERA"
            space.region_3d.view_camera_zoom = 14.
            space.overlay.show_overlays = False
    result = bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True, relative_remap=False)
    require("FINISHED" in result, "Save failed")


def _check(sc, name, v, geo, meta, ticket):
    require(sc.get("look_sha256") == ticket, "Unrelated scene")
    bpy.context.window.scene = sc
    head = sc.objects[sc["head"]]
    require(len(head.data.uv_layers) == 1 and head.data.attributes.get("Chart") is not None,
            "Missing pigment mapping")
    sub = head.modifiers[0]
    require(sub.type == "SUBSURF" and sub.render_levels == 2 and sub.show_render, "Bad surface")
    sub.show_viewport = False
    bpy.context.view_layer.update()
    obj = head.evaluated_get(bpy.context.evaluated_depsgraph_get())
    measured = blender_scene._positions(obj.data.vertices)
    expected = geo["pos_"+name]
    error = float(np.abs(measured-studio.xyz(expected)).max())
    require(error < 5.e-5, "Appearance changed the fitted head")
    projection = blender_scene._camera_error(sc, measured, expected, v)
    require(projection < .025, "Camera diverged")
    sub.show_viewport = True
    bpy.context.view_layer.update()
    counts = {tag:sum(len(obj.data.curves) for obj in bpy.data.collections[sc[tag]].objects
                      if obj.type == "CURVES") for tag in ("hair","brows","lashes","beard")}
    require(bool(counts["hair"]) == (meta["hair"]["style"] != "none"), "Missing hair")
    require(bool(counts["brows"]) == ("brow_"+name in geo) and counts["lashes"] > 0, "Bad brows/lashes")
    require(bool(counts["beard"]) == ("beard_roots" in geo or meta["hair"]["shave"]>0.), "Missing beard")
    require(len(bpy.data.collections[sc["eyes"]].objects) == 2, "Missing eyes")
    return dict(vertices=len(measured), delta_cm=error, pixel_error=projection,
                curves=counts, teeth=bool(sc["teeth"]))


def _render(sc, key, output):
    dest = output/(key+".png")
    require(not dest.exists(), "Render path not empty")
    # Blender 5 treats braces and hashes in output directories as templates.
    # Save the computed still explicitly so local filenames always stay literal.
    print("PortraitFit", key, flush=True)
    result = bpy.ops.render.render(write_still=False, scene=sc.name)
    require("FINISHED" in result, "Still render failed")
    bpy.data.images["Render Result"].save_render(filepath=str(dest), scene=sc)
    require(dest.is_file(), "Still not saved")
    return store.digest(dest)


def _passes(sc, name, meta, output, clay, gray_iris):
    if name.startswith("base_"):
        key = name[5:]+"-base"
        return {key:_render(sc, key, output)}
    files = {}
    def render(mode):
        key = name+"-"+mode
        files[key] = _render(sc, key, output)

    render("full")
    if name == meta["anchor"]:
        matched = sc.camera
        for angle in ("left", "right"):
            sc.camera = sc.objects[sc[angle]]
            render(angle)
        sc.camera = matched
    groups = [bpy.data.collections[sc[tag]] for tag in ("hair", "brows", "lashes", "beard", "teeth") if sc.get(tag)]
    groups[0].hide_render = True
    render("skin")
    for g in groups:
        g.hide_render = True
    head = sc.objects[sc["head"]]
    skin = head.data.materials[0]
    head.data.materials[0] = clay
    eyes = bpy.data.collections[sc["eyes"]].objects
    old = eyes[0].data.materials[0]
    for eye in eyes:
        eye.data.materials[0] = gray_iris
    render("clay")
    head.data.materials[0] = skin
    for eye in eyes:
        eye.data.materials[0] = old
    for g in groups:
        g.hide_render = False
    return files


def reopen(output, geo, meta, ticket, checksum):
    path = output/"look.blend"
    require(store.digest(path) == checksum, "Changed project")
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    scenes = {sc.get("look_id"):sc for sc in bpy.data.scenes}
    require(len(scenes) == len(bpy.data.scenes) and set(scenes) == {k for k, _ in _scenes(meta)},
            "Scene mismatch")
    packed = [i for i in bpy.data.images if i.type not in {"RENDER_RESULT", "COMPOSITING"}]
    require(len(packed) == 2 and all(i.packed_file and list(i.size) == [meta["color"]["texels"]]*2
                                     for i in packed), "External or missing textures")
    first = scenes[meta["anchor"]]
    checks = {}
    for name, v in _scenes(meta):
        sc = scenes[name]
        require(sc["hair"] == first["hair"] and sc.world == first.world and
                sc.objects[sc["head"]].data.materials[0] == first.objects[first["head"]].data.materials[0],
                "Unshared appearance")
        checks[name] = _check(sc, name, v, geo, meta, ticket)
    backend = device(meta["device"])
    clay = studio.material("灰模", (.43,.43,.43), .59)
    gray_iris = look_shader.iris([.071,.071,.071])
    files = {}
    for name, v in _scenes(meta):
        sc = scenes[name]
        bpy.context.window.scene = sc
        sc.cycles.device = "GPU" if backend != "CPU" else "CPU"
        files.update(_passes(sc, name, meta, output, clay, gray_iris))
    store.save(output/"verified.json", dict(appearance=ticket, model=checksum, checks=checks,
               backend=backend, blender=bpy.app.version_string, packed=len(packed), renders=files))


if __name__ == "__main__":
    step, work, expected, *extra = sys.argv[sys.argv.index("--")+1:]
    root = Path(work).resolve()
    params, maps = root/"params.json", root/"maps.npz"
    token = sha256((store.digest(params)+store.digest(maps)).encode()).hexdigest()
    require(token == expected, "Appearance input changed")
    with np.load(maps, allow_pickle=False) as data:
        values = dict(data)
    info = store.load(params)
    if step == "build":
        build(root/"result", values, info, token)
    elif step == "reopen":
        reopen(root/"result", values, info, token, *extra)
    else:
        raise ValueError("Unknown task")
