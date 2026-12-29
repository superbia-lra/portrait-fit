"""Blender-only materials, eye geometry and portrait lighting. No external assets."""
from math import asin, cos, pi, sin

import bpy
from mathutils import Vector
import numpy as np


def xyz(points):
    """Model X/Y/Z to Blender X/-Z/Y, retaining the same numeric scale."""
    return np.asarray(points)[..., (0, 2, 1)] * [1., -1., 1.]


def material(name, rgb, roughness, specular=.32):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1.)
    if mat.node_tree is None:
        mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Specular IOR Level"].default_value = specular
    return mat


def study_material(clay):
    """Optional grayscale, controlled by one Mix factor. No external images."""
    material=clay.copy()
    material.name="观察 · 五官明暗"
    tree=material.node_tree
    bsdf=tree.nodes.get("Principled BSDF")
    attr=tree.nodes.new("ShaderNodeVertexColor")
    attr.layer_name="Tone"
    attr.location=(-630,260)
    mix=tree.nodes.new("ShaderNodeMixRGB")
    mix.name="五官明暗"
    mix.label="强度 · 0 恢复纯灰模"
    mix.location=(-355,260)
    mix.blend_type="MULTIPLY"
    mix.inputs[0].default_value=1.
    mix.inputs[1].default_value=clay.diffuse_color
    tree.links.new(attr.outputs["Color"],mix.inputs[2])
    tree.links.new(mix.outputs["Color"],bsdf.inputs["Base Color"])
    return material


def apply_tone(obj,tone,material):
    # Convert display contrast to a linear RGB multiplier. One scalar per
    # cage vertex; it follows all shape keys and subdivision in Blender.
    attr=obj.data.color_attributes.new(name="Tone",type="FLOAT_COLOR",domain="POINT")
    rgba=np.ones((len(tone),4),np.float32)
    rgba[:,:3]=np.square(np.asarray(tone)[:,None])
    attr.data.foreach_set("color",rgba.ravel())
    obj.data.materials[0]=material


def mesh(collection, name, vertices, faces, mat):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.update()
    if data.validate():
        raise ValueError("Mesh needed repairs")
    data.materials.append(mat)
    data.polygons.foreach_set("use_smooth", np.ones(len(data.polygons), dtype=bool))
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    return obj


def _eye_mesh(radius):
    """A closed sphere with concentric pupil, iris and limbal material zones."""
    segments = 80
    rings = [(asin(r / radius), material_id) for r, material_id in
             [(.12, 1), (.224, 1), (.253, 2), (.308, 3), (.42, 4),
              (.505, 4), (.545, 3), (.585, 2), (.605, 5)]]
    rings += [(a, 0) for a in np.linspace(rings[-1][0], pi, 41)[1:-1]]
    points, faces, zones = [(0., -radius, 0.)], [], []
    for angle, zone in rings:
        first = len(points)
        y, r = -radius * cos(angle), radius * sin(angle)
        for j in range(segments):
            turn = j * 2 * pi / segments
            points.append((r * cos(turn), y, r * sin(turn)))
            a, b = first + j, first + (j + 1) % segments
            faces.append((0, a, b) if first == 1 else (a - segments, a, b, b - segments))
            zones.append(zone)
    last = len(points)
    points.append((0., radius, 0.))
    for j in range(segments):
        faces.append((last, last - segments + (j + 1) % segments, last - segments + j))
        zones.append(0)
    return points, faces, zones


def eyes(collection, centers, radius):
    materials = [material("巩膜", (.54, .54, .53), .29),
                 material("瞳孔", (.006, .008, .010), .085, .48),
                 material("虹膜 · 边缘", (.036, .041, .044), .1),
                 material("虹膜 · 内圈", (.085, .090, .092), .1),
                 material("虹膜 · 灰", (.130, .137, .140), .1),
                 material("虹膜 · 过渡", (.25, .26, .265), .26)]
    vertices, faces, zones = _eye_mesh(radius)
    for side, position in zip(("R", "L"), xyz(centers)):
        eye = mesh(collection, "Eye." + side, vertices, faces, materials[0])
        for mat in materials[1:]:
            eye.data.materials.append(mat)
        eye.data.polygons.foreach_set("material_index", np.asarray(zones, np.int32))
        eye.location = position


def snapshot_eyes(collection, originals, code, gaze):
    """Share immutable sphere meshes, never the per-photo object transforms."""
    forward = Vector((0., -1., 0.))
    for side, direction in zip(("R", "L"), xyz(gaze), strict=True):
        source = originals.objects["Eye." + side]
        eye = source.copy()
        eye.name = code + " · " + source.name
        eye.rotation_mode = "QUATERNION"
        eye.rotation_quaternion = forward.rotation_difference(Vector(direction))
        collection.objects.link(eye)


def _world():
    world = bpy.data.worlds.new("冷灰棚景")
    if world.node_tree is None:
        world.use_nodes = True
    tree = world.node_tree
    # A screen-space falloff for the background only. The sculpt sees uniform ambient light.
    coord = tree.nodes.new("ShaderNodeTexCoord")
    dist = tree.nodes.new("ShaderNodeVectorMath")
    dist.operation = "DISTANCE"
    dist.inputs[1].default_value = (.48, .52, 0.)
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (.137, .162, .188, 1.)
    ramp.color_ramp.elements[1].color = (.039, .051, .067, 1.)
    ramp.color_ramp.elements[1].position = .69
    ray = tree.nodes.new("ShaderNodeLightPath")
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.inputs[1].default_value = (.12, .126, .135, 1.)
    tree.links.new(coord.outputs["Window"], dist.inputs[0])
    tree.links.new(dist.outputs["Value"], ramp.inputs[0])
    tree.links.new(ray.outputs["Is Camera Ray"], mix.inputs[0])
    tree.links.new(ramp.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes["Background"].inputs["Color"])
    for node, position in zip((coord, dist, ramp, ray, mix),
                              ((-1110, -100), (-890, -100), (-680, -100), (-600, 340), (-320, 100))):
        node.location = position
    return world


def studio(collection):
    for name, location, size, energy, color in (
        ("主光 · 柔箱", (-34, -45, 43), 36, 37200, (1., .972, .938)),
        ("补光 · 柔箱", (40, -35, 15), 46, 11100, (.90, .95, 1.)),
        ("轮廓光", (16, 25, 34), 29, 21500, (.91, .944, 1.)),
        ("眼神光", (-10, -38, 7), 5, 1600, (1., 1., 1.)),
    ):
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.color, data.size, data.shape = energy, color, size, "DISK"
        lamp = bpy.data.objects.new(name, data)
        if name == "眼神光":
            lamp.visible_diffuse = False
        lamp.location = location
        lamp.rotation_euler = (Vector((0, 0, -1.5)) - lamp.location).to_track_quat("-Z", "Y").to_euler()
        lamp.hide_select = True
        collection.objects.link(lamp)
    return _world()


def setup_render(scene, world, resolution):
    scene.world = world
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = .01
    scene.unit_settings.length_unit = "CENTIMETERS"
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x = render.resolution_y = resolution
    render.resolution_percentage = 100
    render.pixel_aspect_x = render.pixel_aspect_y = 1.
    render.use_border = render.use_crop_to_border = False
    render.use_stamp = False
    render.filepath = "//"
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16 if resolution >= 512 else 8
    scene.cycles.max_bounces = 3
    scene.cycles.use_denoising = True
    scene.cycles.denoising_use_gpu = False
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = .06
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"


def camera(scene, name):
    data = bpy.data.cameras.new(name)
    data.display_size, data.clip_start, data.clip_end = .8, .025, 10000.
    obj = bpy.data.objects.new(name, data)
    obj.hide_select = True
    scene.collection.objects.link(obj)
    return obj


def neutral_camera(scene, name, degrees):
    # One fixed optical setup for every angle and every candidate.
    obj = camera(scene, name)
    angle = degrees * pi / 180.
    obj.data.lens = 120
    obj.location = (105 * sin(angle), -105 * cos(angle), -2.2)
    obj.rotation_euler = (pi / 2, 0., angle)
    return obj


def viewport():
    """Store a clean, front-facing, warm studio view in the Layout workspace."""
    for area in bpy.context.screen.areas:
        space = area.spaces.active
        if area.type == "VIEW_3D":
            # Keep edit-mode vertices available, while clearing construction
            # lines, lamps and cameras from the initial sculpting view.
            space.overlay.show_overlays = True
            for field in ("floor", "axis_x", "axis_y", "axis_z", "cursor", "extras",
                          "object_origins", "outline_selected", "relationship_lines", "ortho_grid"):
                setattr(space.overlay, "show_" + field, False)
            space.shading.type = "SOLID"
            space.shading.light = "STUDIO"
            space.shading.studio_light = "studio.sl"
            space.shading.color_type = "MATERIAL"
            space.shading.show_cavity = True
            space.shading.cavity_type = "WORLD"
            space.shading.curvature_ridge_factor = .6
            space.shading.curvature_valley_factor = .75
            space.shading.background_type = "WORLD"
            space.lens, space.clip_start, space.clip_end = 90, .1, 2000
            view = space.region_3d
            view.view_perspective = "PERSP"
            view.view_rotation = (2 ** -.5, 2 ** -.5, 0, 0)
            view.view_location = (0, 0, -1.8)
            view.view_distance = 76
        elif area.type == "PROPERTIES":
            space.context = "DATA"
