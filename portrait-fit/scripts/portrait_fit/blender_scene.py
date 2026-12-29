"""Blender entry point. Reconstruct and independently verify a static portrait project."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
import numpy as np

# Blender starts a separate interpreter and can ignore the caller's -B.
# An installed Skill must remain byte-for-byte upgradeable after any run.
if __name__ == "__main__":
    sys.dont_write_bytecode = True

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portrait_fit import blender_studio as studio
from portrait_fit import linkage
from portrait_fit.blender_camera import configure_camera
from portrait_fit.store import digest


NEUTRAL = "00 · 中性 / 编辑"
HEAD = "Head · 中性头模"
BROWS = "Brows · 眉形参考"
BASE = "Basis · 拟合中性"
MANUAL = "Edit · 手动修形"
RESET = "Reset · 回到通用底模"
DETAIL = "Detail · 回到精修前"
VIEW_ACTIONS = (("pose", "Pose · 本张表情细节"), ("motion", "Motion · 本张软组织动作"))
LINK_KEYS = {"eyes": "Link.eyes · 眼周", "fold": "Link.fold · 鼻唇",
             "cheek": "Link.cheek · 面颊", "mouth": "Link.mouth · 口周"}


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _collection(scene, name):
    group = bpy.data.collections.new(name)
    scene.collection.children.link(group)
    return group


def _key(obj, name, points, low=0., high=1., value=0.):
    key = obj.shape_key_add(name=name, from_mix=False)
    _require(key.name == name, "Shape-key name collision or truncation")
    key.slider_min, key.slider_max, key.value = low, high, value
    key.data.foreach_set("co", np.ascontiguousarray(studio.xyz(points), np.float32).ravel())
    key.lock_shape = name != MANUAL


LOCAL=dict(eyes="眼周",nose="鼻部",lips="唇形",chin="下巴",jaw="下颌")


def _local_keys(geo):
    for area,label in LOCAL.items():
        if "local_"+area in geo:
            yield "Local · 减弱"+label,geo["local_"+area]


def _tissue_keys(geo, meta):
    # A captured reduction already lives in Edit. Its original field stays in
    # the numerical neutral, but must not become a second editable slider.
    if meta.get("manual_mask") is None:
        for area in meta.get("tissue_regions", ()):
            yield "Tissue · " + area, geo["tissue_" + area]


def _volume_keys(geo, meta):
    if meta.get("manual_mask") is None:
        for area in meta.get("sculpt_regions", ()):
            yield "Volume · " + area, geo["sculpt_" + area]


def _basis(geo, meta):
    # Tissue values are absolute fractions: one is the fit, zero undoes it.
    # Snapshots and the portable archive keep the fully composed neutral.
    return geo["neutral"] - sum(part for _, part in _tissue_keys(geo, meta))


def _validate_tissue(geo, meta):
    for prefix in ("tissue_", "sculpt_"):
        regions = meta.get(prefix + "regions", [])
        _require(isinstance(regions, list) and all(isinstance(r, str) for r in regions)
                 and len(set(regions)) == len(regions)
                 and set(regions) <= {"arch", "orbital", "malar", "buccal", "chin_pad"},
                 "Malformed tissue manifest")
        _require({prefix + r for r in regions} == {k for k in geo if k.startswith(prefix)},
                 "Missing or unexpected tissue geometry")
        for region in regions:
            field = geo[prefix + region]
            _require(field.shape == geo["V"].shape and field.dtype.kind in "fiu"
                     and np.isfinite(field).all(), "Malformed tissue geometry")


def _view_action(base, action):
    vertices = base.copy()
    vertices[np.asarray(action["indices"], int)] += np.asarray(action["offsets"], float)
    return vertices


def _linkage_fields(view, geo, meta):
    """Recheck the portable archive with the NumPy-only sparse decoder."""
    return linkage.components(SimpleNamespace(V=geo["V"], fingerprint=meta["fingerprint"]), view)


def _head(scene, geo, meta, clay, view=None):
    name = HEAD if view is None else scene.name + " · 表情"
    group = _collection(scene, "01 · 雕塑" if view is None else name)
    # The main scene keeps a reversible edit key. Static snapshots include
    # the same displacement under their independent expression controls.
    neutral = _basis(geo, meta) if view is None else geo["neutral"] + geo["manual"]
    obj = studio.mesh(group, name, studio.xyz(neutral).tolist(), geo["F"].tolist(), clay)
    obj.shape_key_add(name=BASE, from_mix=False).lock_shape = True
    if view is None:
        _key(obj, MANUAL, neutral + geo["manual"], value=1.)
        _key(obj, RESET, geo["V"])
        if "detail" in geo:
            _key(obj, DETAIL, neutral - geo["detail"])
            for name,part in _local_keys(geo):
                _key(obj,name,neutral-part)
        for name, part in _tissue_keys(geo, meta):
            _key(obj, name, neutral + part, value=1.)
        for name, part in _volume_keys(geo, meta):
            _key(obj, name, neutral + part, low=-1.)
        for label, offset in zip(meta["shape_names"], geo["dV"]):
            _key(obj, "Shape · " + label, neutral + offset, -3., 3.)
        # Smooth only the five neutral beauty renders. The measured cage stays exact.
        subd = obj.modifiers.new("仅渲染 · 柔化表面", "SUBSURF")
        subd.show_viewport, subd.render_levels = False, 2
    for i, (label, offset) in enumerate(zip(meta["expression_names"], geo["dE"])):
        value = 0. if view is None else view["expression"][i]
        _key(obj, "Expr · " + label, neutral + offset, 0. if label == "jaw_open" else -1.5, 1.5, value)
    if view is not None:
        for key, label in VIEW_ACTIONS:
            if view.get(key):
                _key(obj, label, _view_action(neutral, view[key]), value=1.)
        fields = _linkage_fields(view, geo, meta)
        for area, delta in fields.items():
            _key(obj, LINK_KEYS[area], neutral + delta, value=1.)
        if fields:
            scene["逐照联动"] = ("Link 各区从 1 调到 0 可单独撤回。全部归零恢复原快照，保留原表情、Pose 和 Motion。"
                                 "快照调节仅供对照，接收手改只读取中性场景。")
    obj.active_shape_key_index = 1
    scene["head"] = obj.name
    return obj


def _mask(view):
    return json.dumps([view["weights"], view["used_ids"]], separators=(",", ":"))


def build(path, data, geo, meta, meta_hash):
    _require(not path.exists(), "Refusing to replace a scene")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    main = bpy.context.scene
    main.name = NEUTRAL
    main["run_id"], main["scene_sha256"] = meta["run_id"], meta_hash
    main["fingerprint"] = meta["fingerprint"]
    main["使用说明"] = "在 Edit 键修形。顶部场景菜单可切到每张照片的静态快照，数字键盘 0 查看机位。"
    if "detail" in geo:
        main["精修对照"] = "将 Detail 设为 1 可查看精修前结构，保留 Edit 手调。接收手改或使用 Reset 前请将 Detail 归零。"
    if any(True for _ in _local_keys(geo)):
        main["分区调节"]="Local 从 0 到 1 分区减弱自动精修。请保持 Detail 和 Reset 为 0。接收后将保留为手改。"
    if any(True for _ in _tissue_keys(geo, meta)):
        main["软组织调节"] = ("Tissue 各区从 1 调到 0 可分别撤回。接收时变化量将转入 Edit。"
                            "用 Reset 回到底模前，请先将其余形态键归零。")
    if any(True for _ in _volume_keys(geo, meta)):
        main["手动体积"] = "Volume 初始值为 0，可在 -1 到 1 之间调整各区体积。接收时变化量将转入 Edit。"
    main["眼球"] = "眼球按拟合结果独立放置。调整眼距、眼高、眼深或退回通用头形后请复核位置。"
    clay = studio.material("灰色陶土", (.45, .436, .418), .63)
    head = _head(main, geo, meta, clay)
    tone_material=studio.study_material(clay) if "tone" in geo else None
    eyes = _collection(main, "02 · 眼球")
    studio.eyes(eyes, geo["eye_centers"], float(geo["eye_radius"]))
    if meta["brows_sha256"]:
        with np.load(data / "brows.npz", allow_pickle=False) as brows:
            obj = studio.mesh(_collection(main, "03 · 可选眉形"), BROWS,
                              studio.xyz(brows["V"]).tolist(), brows["F"].tolist(),
                              studio.material("眉 · 灰褐色", (.088, .066, .056), .73))
            obj.hide_render = True
            brow_faces=brows["F"].tolist()
            brow_material=obj.data.materials[0]
            if "arch_shade" in geo:
                brow_material=studio.study_material(clay)
                brow_material.name="眉 · 局部浓淡"
                studio.apply_tone(obj,geo["arch_shade"],brow_material)
    lights = _collection(main, "04 · 柔光棚")
    world = studio.studio(lights)
    studio.setup_render(main, world, meta["resolution"])
    for angle, name, _ in meta["angles"]:
        camera = studio.neutral_camera(main, name, angle)
        if angle == 0:
            main.camera = camera
    for view in meta["views"]:
        code = f"P{view['index'] + 1:02d}"
        scene = bpy.data.scenes.new(code + " · 对照快照")
        scene["run_id"], scene["index"], scene["mask"] = meta["run_id"], view["index"], _mask(view)
        if "gaze" in view:
            studio.snapshot_eyes(_collection(scene, code + " · 眼球"), eyes, code, view["gaze"])
        else:
            # Legacy numeric archives had one neutral pair shared by all scenes.
            scene.collection.children.link(eyes)
        scene.collection.children.link(lights)
        studio.setup_render(scene, world, meta["resolution"])
        snapshot = _head(scene, geo, meta, clay, view)
        if tone_material:
            studio.apply_tone(snapshot,geo["tone"],tone_material)
            scene["明暗观察"]="材质预览可见。材质的五官明暗节点将系数改为 0 恢复灰模。"
        brow_key="brow_"+str(view["index"])
        if brow_key in geo:
            guide=studio.mesh(_collection(scene,code+" · 可选眉形"),code+" · 眉形",
                              studio.xyz(geo[brow_key]).tolist(),brow_faces,brow_material)
            if "arch_shade" in geo:
                studio.apply_tone(guide,geo["arch_shade"],brow_material)
            scene["brow"]=guide.name
        scene.view_layers[0].objects.active = snapshot
        obj = studio.camera(scene, code + " · 拟合机位")
        configure_camera(scene, obj, **{k: view[k] for k in ("width", "height", "K", "R", "t")})
    bpy.context.view_layer.update()
    bpy.context.view_layer.objects.active = head
    head.select_set(True)
    studio.viewport()
    result = bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True, relative_remap=False)
    _require("FINISHED" in result, "Blender could not save the project")


def _positions(points):
    xyz = np.empty((len(points), 3), np.float32)
    points.foreach_get("co", xyz.ravel())
    return xyz


def _match(actual, expected, reason, tol=4e-6):
    _require(np.allclose(actual, expected, rtol=0., atol=tol), reason)


def _fixed_keys(geo, meta):
    """Expected non-Edit coordinates for both cold opening and user-copy capture."""
    neutral = _basis(geo, meta)
    expected = [(BASE, neutral), (RESET, geo["V"])]
    if "detail" in geo:
        expected.append((DETAIL, neutral - geo["detail"]))
    expected.extend((name, neutral - part) for name, part in _local_keys(geo))
    expected.extend((name, neutral + part) for name, part in _tissue_keys(geo, meta))
    expected.extend((name, neutral + part) for name, part in _volume_keys(geo, meta))
    for prefix, labels, offsets in [("Shape", "shape_names", "dV"), ("Expr", "expression_names", "dE")]:
        expected.extend((prefix + " · " + name, neutral + delta)
                        for name, delta in zip(meta[labels], geo[offsets], strict=True))
    return expected


def _validate_keys(head, geo, meta):
    _require(head.data.shape_keys.use_relative, "Absolute keys")
    keys = head.data.shape_keys.key_blocks
    expected = _fixed_keys(geo, meta) + [(MANUAL, _basis(geo, meta) + geo["manual"])]
    enabled = {BASE, MANUAL, *(name for name, _ in _tissue_keys(geo, meta))}
    _require(len(keys) == len(expected) and set(keys.keys()) == {name for name, _ in expected},
             "Unexpected shape keys")
    for name, coords in expected:
        key = keys[name]
        _require(key.relative_key == keys[BASE] and not key.mute and not key.vertex_group, "Key reference")
        _require(key.lock_shape == (name != MANUAL), "Unexpected shape lock")
        _match(key.value, float(name in enabled), "Residual shape-key value")
        _match(_positions(key.data), studio.xyz(coords), "Shape-key delta differs")
    _require(not keys[MANUAL].lock_shape and head.active_shape_key == keys[MANUAL], "Manual layer")
    _require(np.array_equal([list(p.vertices) for p in head.data.polygons], geo["F"]), "Topology mismatch")


def _exercise_edits(head, geo, meta):
    """Exercise reversible edits in memory only, before rendering the restored scene."""
    keys = head.data.shape_keys.key_blocks
    point = keys[MANUAL].data[0]
    saved = point.co.copy()

    def evaluated():
        head.data.shape_keys.update_tag()
        bpy.context.view_layer.update()
        obj = head.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return _positions(obj.data.vertices)

    initial = studio.xyz(geo["neutral"] + geo["manual"])
    point.co = saved + Vector((0., 0., .02))
    _match(evaluated()[0], initial[0] + [0., 0., .02], "Manual edit failed")
    point.co = saved
    for name,part in _local_keys(geo):
        keys[name].value=.5
        _match(evaluated(),studio.xyz(geo["neutral"]+geo["manual"]-.5*part),"Regional slider")
        keys[name].value=0.
    if "detail" in geo:
        keys[DETAIL].value = 1.
        _match(evaluated(), studio.xyz(geo["neutral"] - geo["detail"] + geo["manual"]),
               "Detail comparison altered manual edits")
        keys[DETAIL].value = 0.
    tissue = list(_tissue_keys(geo, meta))
    for name, part in _volume_keys(geo, meta):
        for amount in (-1., 1.):
            keys[name].value = amount
            _match(evaluated(), initial + amount * studio.xyz(part), "Signed volume slider")
        keys[name].value = 0.
    for name, part in tissue:
        for fraction in (.5, 0.):
            keys[name].value = fraction
            _match(evaluated(), initial - (1. - fraction) * studio.xyz(part), "Tissue slider")
        keys[name].value = 1.
    for name, _ in tissue:
        keys[name].value = 0.
    if tissue:
        _match(evaluated(), studio.xyz(_basis(geo, meta) + geo["manual"]), "Tissue reset")
    keys[MANUAL].value = 0.
    keys[RESET].value = 1.
    _match(evaluated(), studio.xyz(geo["V"]), "Cannot reset to generic head")
    keys[RESET].value = 0.
    keys[MANUAL].value = 1.
    for name, _ in tissue:
        keys[name].value = 1.
    _match(evaluated(), studio.xyz(geo["neutral"] + geo["manual"]), "Cannot restore edits")


def _validate_eyes(scene, geo, view=None):
    gaze = view.get("gaze") if view is not None else None
    prefix = f"P{view['index'] + 1:02d} · " if gaze is not None else ""
    directions = gaze if gaze is not None else [[0., 0., 1.]] * 2
    measured = []
    for side, center, target in zip(("R", "L"), studio.xyz(geo["eye_centers"]), directions, strict=True):
        eye = scene.objects[prefix + "Eye." + side]
        _match(eye.matrix_world.translation, center, "Eye center")
        vertices = _positions(eye.data.vertices)
        _match(np.linalg.norm(vertices, axis=1), geo["eye_radius"], "Eye radius")
        rotation = np.asarray(eye.matrix_world.to_3x3())
        _match(rotation.T @ rotation, np.eye(3), "Scaled eye")
        _match(np.linalg.det(rotation), 1., "Mirrored eye")
        # The first vertex is the pupil pole. Measure it after object rotation.
        direction = (rotation @ vertices[0]) / geo["eye_radius"]
        actual = direction[[0, 2, 1]] * [1., 1., -1.]
        _match(actual, target, "Photo or neutral gaze changed")
        measured.append(actual.tolist())
        _require(len(eye.data.materials) >= 5, "Missing iris or pupil")
    return measured


def _validate_view(head):
    _require(bpy.context.view_layer.objects.active == head, "Wrong active object")
    spaces = [a.spaces.active for a in bpy.context.screen.areas if a.type == "VIEW_3D"]
    _require(spaces, "Missing 3D viewport")
    for space in spaces:
        view = space.region_3d
        _require(view.view_perspective == "PERSP" and not space.overlay.show_extras
                 and space.overlay.show_overlays and 65 < view.view_distance < 90, "Viewport setup")
        _match(view.view_rotation @ Vector((0, 0, -1)), [0, 1, 0], "Not a front view")


def _camera_error(scene, points, target, view):
    # Compare Blender's own pixel projection of every evaluated vertex to the
    # independently reconstructed pinhole projection in model axes.
    camera = target @ np.asarray(view["R"]).T + view["t"]
    _require(np.all(camera[:, 2] > 0), "Behind camera")
    pix = camera @ np.asarray(view["K"]).T
    expected = pix[:, :2] / pix[:, 2:]
    uv = np.array([world_to_camera_view(scene, scene.camera, Vector(v)) for v in points])
    measured = np.column_stack((uv[:, 0], 1. - uv[:, 1])) * [view["width"], view["height"]] - .5
    error = float(np.max(np.linalg.norm(measured - expected, axis=1)))
    _require(error <= .25, "Blender projection error exceeds 0.25 px")
    return error


def _check_arch(obj,geo):
    attr=obj.data.color_attributes["Tone"]
    rgba=np.empty(len(attr.data)*4,np.float32)
    attr.data.foreach_get("color",rgba)
    _match(rgba.reshape(-1,4)[:,0],np.square(geo["arch_shade"]),"Brow shading mismatch")
    _require(obj.data.materials[0].node_tree.nodes["五官明暗"].inputs[0].default_value==1.,"Brow shader")


def _exercise_linkage(obj, fields, basis, parent):
    """Read the evaluated cage at every on/off combination and at half strength."""
    shapes = obj.data.shape_keys
    keys = shapes.key_blocks
    expected = {LINK_KEYS[area] for area in fields}
    _require({name for name in keys.keys() if name.startswith("Link.")} == expected,
             "Missing or unexpected linkage keys")
    if not fields:
        return 0
    _require(shapes.use_relative and not shapes.animation_data and not obj.show_only_shape_key,
             "Non-static linkage keys")
    _match(_positions(keys[BASE].data), studio.xyz(basis), "Snapshot basis changed")
    controls = []
    for area, delta in fields.items():
        key = keys[LINK_KEYS[area]]
        _require(key.relative_key == keys[BASE] and key.lock_shape and not key.mute
                 and not key.vertex_group and key.slider_min == 0. and key.slider_max == 1.
                 and key.value == 1., "Linkage key reference or range")
        _match(_positions(key.data), studio.xyz(basis + delta), "Linkage key coordinates")
        controls.append((key, delta))

    def check(amounts):
        target = parent.copy()
        for (key, delta), amount in zip(controls, amounts, strict=True):
            key.value = amount
            target += amount * delta
        shapes.update_tag()
        bpy.context.view_layer.update()
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        _match(_positions(evaluated.data.vertices), studio.xyz(target), "Linkage slider mismatch")

    n = len(controls)
    for i in range(n):
        check([.5 if j == i else 1. for j in range(n)])
    if n > 1:
        check([.5] * n)
    # All-zero is the previous snapshot. The final all-one state restores the fit.
    for amounts in product((0., 1.), repeat=n):
        check(amounts)
    return 2 ** n


def _switch(scene, view, geo, meta):
    bpy.context.window.scene = scene
    bpy.context.view_layer.update()
    _require(bpy.context.scene == scene and scene["run_id"] == meta["run_id"], "Wrong scene")
    render = scene.render
    w, h = render.resolution_x, render.resolution_y
    aspect = [render.pixel_aspect_x, render.pixel_aspect_y]
    _require(not render.use_border and not render.use_crop_to_border and render.resolution_percentage == 100,
             "Unexpected render crop or scale")
    obj = scene.objects[scene["head"]]
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    _match(np.asarray(evaluated.matrix_world), np.eye(4), "Model transform")
    points = _positions(evaluated.data.vertices)
    gaze = _validate_eyes(scene, geo, view)
    if view is None:
        _require(w == h == meta["resolution"] and aspect == [1., 1.] and scene.camera.name == "front",
                 "Neutral frame")
        _match(points, studio.xyz(geo["neutral"] + geo["manual"]), "Neutral geometry")
        _require("Tone" not in obj.data.color_attributes,"Neutral has snapshot tones")
        return dict(index=None, width=w, height=h, pixel_aspect=aspect, gaze=gaze)
    _require(scene["index"] == view["index"] and scene["mask"] == _mask(view), "Wrong view or mask")
    _require((w, h) == (view["width"], view["height"]), "Frame mismatch")
    fx, fy = view["K"][0][0], view["K"][1][1]
    _match(aspect, [max(1., fy / fx), max(1., fx / fy)], "Pixel aspect")
    brow_key="brow_"+str(view["index"])
    if brow_key in geo:
        brow=scene.objects[scene["brow"]]
        _match(_positions(brow.data.vertices),studio.xyz(geo[brow_key]),"Posed brow mismatch")
        if "arch_shade" in geo:
            _check_arch(brow,geo)
    if "tone" in geo:
        attr=obj.data.color_attributes["Tone"]
        rgba=np.empty(len(attr.data)*4,np.float32)
        attr.data.foreach_get("color",rgba)
        _match(rgba.reshape(-1,4)[:,0],np.square(geo["tone"]),"Tone mismatch")
        mat=obj.data.materials[0]
        _require(mat.node_tree.nodes["五官明暗"].inputs[0].default_value==1.,"Tone switch")
    expression = [obj.data.shape_keys.key_blocks["Expr · " + n].value for n in meta["expression_names"]]
    _match(expression, view["expression"], "Expression mismatch")
    target = geo["neutral"] + geo["manual"] + np.einsum("i,ijk->jk", view["expression"], geo["dE"])
    keys = obj.data.shape_keys.key_blocks
    for key, label in VIEW_ACTIONS:
        _require((label in keys) == bool(view.get(key)), "Missing or unexpected photo action")
        if not view.get(key):
            continue
        action = keys[label]
        _require(action.relative_key == keys[BASE] and action.lock_shape and not action.mute
                 and not action.vertex_group, "Photo action reference")
        _match(action.value, 1., "Photo action missing")
        _match(_positions(action.data), studio.xyz(_view_action(geo["neutral"] + geo["manual"], view[key])),
               "Photo action coordinates changed")
        target = _view_action(target, view[key])
    fields = _linkage_fields(view, geo, meta)
    combinations = _exercise_linkage(obj, fields, geo["neutral"] + geo["manual"], target)
    for delta in fields.values():
        target += delta
    _match(points, studio.xyz(target), "Evaluated shape mismatch")
    return dict(index=view["index"], width=w, height=h, pixel_aspect=aspect, gaze=gaze,
                view_action=bool(view.get("pose")), view_motion=bool(view.get("motion")),
                view_linkage=bool(fields), linkage_controls=list(fields), linkage_combinations=combinations,
                mask_sha256=sha256(scene["mask"].encode()).hexdigest(),
                expression_sha256=sha256(np.asarray(expression, "<f4").tobytes()).hexdigest(),
                max_error_px=_camera_error(scene, points, target, view))


def reopen(path, geo, meta, meta_hash, blend_hash):
    _require(digest(path) == blend_hash, "Unexpected project")
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=True, use_scripts=False)
    main = bpy.context.scene
    _require(main.name == NEUTRAL and main["scene_sha256"] == meta_hash
             and main["fingerprint"] == meta["fingerprint"], "Wrong project or source")
    _require(not bpy.data.libraries and not bpy.data.texts and not bpy.data.actions
             and not any(im.source != "VIEWER" for im in bpy.data.images), "External or dynamic data")
    head = main.objects[HEAD]
    _validate_view(head)
    _validate_keys(head, geo, meta)
    _exercise_edits(head, geo, meta)
    brows = main.objects.get(BROWS)
    _require(bool(brows) == bool(meta["brows_sha256"]) and
             (not brows or (brows.hide_render and brows.visible_get())), "Brow visibility")
    if "arch_shade" in geo:
        _check_arch(brows,geo)
    snapshots = {s["index"]: s for s in bpy.data.scenes if s != main}
    sequence = [_switch(snapshots[v["index"]], v, geo, meta) for v in meta["views"] + meta["views"][:1]]
    _require(sequence[0] == sequence[-1], "First camera did not round-trip")
    linked = [item for item in sequence[:-1] if item["view_linkage"]]
    sequence.append(_switch(main, None, geo, meta))
    out = path.parent / "review" / "neutral"
    out.mkdir(parents=True)
    renders = {}
    for angle, name, _ in meta["angles"]:
        main.camera = main.objects[name]
        _match(main.camera.data.lens, 120., "Neutral lens")
        _match(main.camera.location.xy.length, 105., "Neutral distance", tol=1e-5)
        target = out / (name + ".png")
        # The project directory can contain literal '#' or '{...}'. Passing it
        # through render.filepath would expand it as a frame/path template.
        _require("FINISHED" in bpy.ops.render.render(), "Render failed")
        bpy.data.images["Render Result"].save_render(filepath=str(target), scene=main)
        renders[name] = digest(target)
    _require(len(set(renders.values())) == 5, "Repeated neutral renders")
    main.camera = main.objects["front"]
    _switch(main, None, geo, meta)
    return dict(ok=True, run_id=meta["run_id"], blender=bpy.app.version_string,
                blend_sha256=blend_hash, scene_sha256=meta_hash, sequence=sequence,
                max_projection_error_px=max(s["max_error_px"] for s in sequence[:-1]),
                neutral_restored=True, editable_front_view=True, manual_reset_roundtrip=True,
                detail_reset_roundtrip="detail" in geo,
                local_controls=[k for k in LOCAL if "local_"+k in geo],
                tissue_controls=[name.removeprefix("Tissue · ") for name, _ in _tissue_keys(geo, meta)],
                tissue_reset_roundtrip=any(True for _ in _tissue_keys(geo, meta)),
                volume_controls=[name.removeprefix("Volume · ") for name, _ in _volume_keys(geo, meta)],
                volume_reset_roundtrip=any(True for _ in _volume_keys(geo, meta)),
                motion_snapshots=sum(bool(v.get("motion")) for v in meta["views"]),
                linkage_snapshots=len(linked), linkage_reset_roundtrip=bool(linked),
                linkage_controls=[area for area in LINK_KEYS
                                  if any(area in item["linkage_controls"] for item in linked)],
                tone_snapshots=len(meta["views"]) if "tone" in geo else 0,
                brow_shading="arch_shade" in geo,
                posed_brows=sum("brow_"+str(view["index"]) in geo for view in meta["views"]),
                vertices=len(head.data.vertices), renders=renders,
                shape_keys=len(head.data.shape_keys.key_blocks), brows=bool(brows), neutral_brows_hidden=True)


def main(step, source, output, run_id, expected):
    data = Path(source)
    path = Path(output) / "head.blend"
    meta_hash = digest(data / "scene.json")
    meta = json.loads((data / "scene.json").read_text(encoding="utf-8"))
    _require(meta["schema"] == 1 and meta["run_id"] == run_id, "Wrong scene state")
    _require(digest(data / "geometry.npz") == meta["geometry_sha256"], "Geometry changed")
    if meta["brows_sha256"]:
        _require(digest(data / "brows.npz") == meta["brows_sha256"], "Brow mesh changed")
    with np.load(data / "geometry.npz", allow_pickle=False) as packed:
        geo = dict(packed)
    _require(meta.get("has_detail", False) == ("detail" in geo), "Missing or unexpected detail")
    basis = geo["V"] + np.einsum("i,ijk->jk", geo["beta"], geo["dV"])
    if "detail" in geo:
        _require(geo["detail"].shape == basis.shape and np.isfinite(geo["detail"]).all(),
                 "Malformed detail geometry")
        basis += geo["detail"]
    _validate_tissue(geo, meta)
    for region in meta.get("tissue_regions", ()):
        basis += geo["tissue_" + region]
    _match(basis, geo["neutral"], "Wrong basis")
    _match(geo["eyes"] + np.einsum("i,ijk->jk", geo["beta"], geo["d_eyes"]), geo["eye_centers"], "Eyes")
    if step == "build":
        _require(meta_hash == expected, "Scene state changed before construction")
        build(path, data, geo, meta, meta_hash)
    elif step == "reopen":
        proof = reopen(path, geo, meta, meta_hash, expected)
        with (path.parent / "reopen.json").open("x", encoding="utf-8") as fp:
            json.dump(proof, fp, allow_nan=False, indent=2)
    else:
        raise ValueError("Unknown scene stage")


if __name__ == "__main__":
    main(*sys.argv[sys.argv.index("--") + 1:])
