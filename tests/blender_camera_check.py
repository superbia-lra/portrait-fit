"""Blender-only cross-check using its native projection of exported world points."""

import json
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "portrait-fit" / "scripts"))
from portrait_fit.blender_camera import configure_camera


def main(source, result):
    payload = json.loads(source.read_text(encoding="utf-8"))
    scene = bpy.context.scene
    camera = bpy.data.objects.new("Projection check", bpy.data.cameras.new("Pinhole"))
    scene.collection.objects.link(camera)
    outputs = []
    for case in payload["cases"]:
        configure_camera(scene, camera, **case)
        bpy.context.view_layer.update()
        assert scene.camera == camera and scene.render.resolution_percentage == 100
        assert scene.render.resolution_x == case["width"]
        assert scene.render.resolution_y == case["height"]
        pixels = []
        for x, y, z in payload["points"]:
            u, v, depth = world_to_camera_view(scene, camera, Vector((x, -z, y)))
            assert depth > 0
            # Blender returns lower-left frame edges, not top-left pixel centers.
            pixels.append([u * case["width"] - 0.5, (1 - v) * case["height"] - 0.5])
        outputs.append(pixels)
    result.write_text(json.dumps(outputs, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main(*map(Path, sys.argv[sys.argv.index("--") + 1:]))
