"""Transfer a fitted pinhole camera into Blender using only Python's stdlib."""

from math import isfinite


def configure_camera(scene, camera_object, width, height, K, R, t):
    """Set a Blender perspective camera for a mesh exported as (x, -z, y).

    K uses top-left pixel centers. R and t map head coordinates to OpenCV
    camera space. The camera should be unparented and free of constraints.
    """
    (fx, skew, cx), (yx, fy, cy), (zx, zy, zz) = K
    (a, b, c), (d, e, f), (g, h, i) = R
    tx, ty, tz = t
    if not all(map(isfinite, (width, height, fx, fy, cx, cy,
                              a, b, c, d, e, f, g, h, i, tx, ty, tz))):
        raise ValueError("Camera parameters must be finite")
    if (min(width, height, fx, fy) <= 0 or int(width) != width or int(height) != height
            or (skew, yx, zx, zy, zz) != (0, 0, 0, 0, 1)):
        raise ValueError("Expected positive image dimensions and zero-skew intrinsics")
    # A zero matrix or a reflection would silently introduce scale into the camera.
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    for row, u in enumerate(R):
        for col, v in enumerate(R):
            product = sum(x * y for x, y in zip(u, v))
            if determinant <= 0 or abs(product - int(row == col)) > 1e-6:
                raise ValueError("R must be a proper rotation")

    render = scene.render
    render.resolution_x = int(width)
    render.resolution_y = int(height)
    render.resolution_percentage = 100
    render.pixel_aspect_x = max(1.0, fy / fx)
    render.pixel_aspect_y = max(1.0, fx / fy)
    data = camera_object.data
    data.type = "PERSP"
    # Force the same reference axis for portrait and landscape images.
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    data.lens = fx * data.sensor_width / width
    data.shift_x = ((width - 1) * 0.5 - cx) / width
    data.shift_y = (cy - (height - 1) * 0.5) * (fx / fy) / width

    # Let A map (x,y,z) to (x,-z,y). Blender's camera points down local -Z
    # with +Y up. Its world basis is A R^T diag(1,-1,-1), origin -A R^T t.
    # Blender's RNA setter accepts the four COLUMNS when given plain tuples.
    camera_object.matrix_world = (
        (a, -c, b, 0.0),
        (-d, f, -e, 0.0),
        (-g, i, -h, 0.0),
        (-(a * tx + d * ty + g * tz), c * tx + f * ty + i * tz,
         -(b * tx + e * ty + h * tz), 1.0),
    )
    scene.camera = camera_object
