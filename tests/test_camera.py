import json
from math import cos, radians, sin
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from portrait_fit.blender_camera import configure_camera
from portrait_fit.camera import initial_pose, intrinsics, project


FRONT = np.diag([1.0, -1.0, -1.0])
POINTS = np.array([
    [-0.64, 0.43, 0.02], [0.65, 0.42, -0.02], [0.04, -0.03, 0.48],
    [-0.41, -0.38, 0.16], [0.4, -0.39, 0.15], [-0.01, -0.86, 0.02],
    [-0.93, 0.03, -0.61], [0.94, 0.05, -0.56], [0.15, 0.82, -0.08],
])
K = np.array([[900.0, 0.0, 399.5], [0.0, 900.0, 299.5], [0.0, 0.0, 1.0]])
T = np.array([0.12, -0.03, 5.2])


def test_front_pixel_centers_and_custom_principal():
    np.testing.assert_array_equal(intrinsics(800, 600, 900), K)
    np.testing.assert_array_equal(intrinsics(801, 601, 900)[:2, 2], [400, 300])
    np.testing.assert_array_equal(intrinsics(800, 600, 900, (89, 101))[:2, 2], [89, 101])
    uv = project([[1, 2, 0], [-1, -2, 1]], K, FRONT, [0, 0, 10])
    np.testing.assert_allclose(uv, [[489.5, 119.5], [299.5, 499.5]], atol=1e-6, rtol=0)


@pytest.mark.parametrize("angles", [(0, 0, 0), (11, -49, 26), (-22, 74, -15)])
@pytest.mark.parametrize("count,scale", [(4, 1e-3), (9, 1.0), (9, 1000.0)])
def test_pose_recovers_known_motion(angles, count, scale):
    points = POINTS[:count] * scale
    R = Rotation.from_euler("xyz", angles, degrees=True).as_matrix() @ FRONT
    t = T * scale
    k = intrinsics(720, 1280, 1142, principal=(380.1, 550.3))
    xy = project(points, k, R, t)
    r_est, t_est = initial_pose(points, xy, k)
    assert r_est.shape == (3, 3) and t_est.shape == (3,)
    np.testing.assert_allclose(r_est, R, atol=1e-6, rtol=0)
    np.testing.assert_allclose(t_est / scale, T, atol=1e-6, rtol=0)
    np.testing.assert_allclose(project(points, k, r_est, t_est), xy, atol=1e-5, rtol=0)


def test_pose_handles_strided_observations_and_pixel_noise():
    R = Rotation.from_euler("xyz", [8, 48, 17], degrees=True).as_matrix() @ FRONT
    xy = project(POINTS, K, R, T)
    measured = xy + np.random.default_rng(27).normal(scale=0.4, size=xy.shape)
    r_est, t_est = initial_pose(POINTS[::-1], measured[::-1], K)
    residual = project(POINTS, K, r_est, t_est) - xy
    assert np.max(np.linalg.norm(residual, axis=1)) < 1.0


def test_four_point_pose_rejects_wrong_local_minimum():
    points = POINTS[[5, 8, 3, 0]]
    r = Rotation.from_euler("xyz", [-4, -22, 22], degrees=True).as_matrix() @ FRONT
    xy = project(points, K, r, T)
    r_est, t_est = initial_pose(points, xy, K)
    angle = np.degrees(Rotation.from_matrix(r_est @ r.T).magnitude())
    error = np.linalg.norm(project(points, K, r_est, t_est) - xy, axis=1).max()
    print(f"Four-point pose error {angle:.9g} degrees, {error:.9g} px")
    assert angle < 1e-5 and error < 1e-5
    np.testing.assert_allclose(t_est, T, atol=1e-6, rtol=0)


def test_pose_roundtrip_for_off_origin_planar_points():
    points = POINTS.copy()
    points[:, 2] = 0.0
    points += [1.0, -2.0, 3.0]
    r = Rotation.from_euler("xyz", [8, 45, 26], degrees=True).as_matrix() @ FRONT
    t = T - r @ np.array([1.0, -2.0, 3.0])
    xy = project(points, K, r, t)
    recovered_r, recovered_t = initial_pose(points, xy, K)
    np.testing.assert_allclose(recovered_r, r, atol=1e-6, rtol=0)
    np.testing.assert_allclose(recovered_t, t, atol=1e-6, rtol=0)


@pytest.mark.parametrize("args", [
    (0, 20, 2), (20, -2, 2), (20, 3, 0), (20, 3, np.inf),
    (20, 3, 1, (4, np.nan)), (20, 3, 1, (4, 4, 4)),
])
def test_bad_intrinsics(args):
    with pytest.raises(ValueError):
        intrinsics(*args)


@pytest.mark.parametrize("args", [
    ([[0, np.nan, 0]], K, FRONT, T), ([[0, 0]], K, FRONT, T),
    ([[0, 0, 10]], K, FRONT, T), ([[0, 0, T[2]]], K, FRONT, T),
    (POINTS, K, np.zeros((3, 3)), T), (POINTS, K, FRONT, [0, 1, np.inf]),
    (POINTS, np.zeros((3, 3)), FRONT, T),
])
def test_bad_projection(args):
    with pytest.raises(ValueError):
        project(*args)


def test_pose_rejects_degenerate_or_invalid_correspondences():
    xy = project(POINTS, K, FRONT, T)
    for points, pixels, k in [
        (POINTS[:3], xy[:3], K), (POINTS, xy[:-1], K), (POINTS, xy, np.zeros_like(K)),
        (POINTS[:4], np.ones((4, 2)), K), (np.arange(27).reshape(9, 3), xy, K),
        (POINTS[[0, 1, 2, 2]], xy[:4], K), (POINTS[:4], xy[[0, 1, 2, 2]], K),
        (np.arange(12).reshape(4, 3), xy[:4], K), (POINTS[:4], np.arange(8).reshape(4, 2), K),
        (POINTS * np.nan, xy, K), (POINTS, xy * np.nan, K),
    ]:
        with pytest.raises(ValueError):
            initial_pose(points, pixels, k)


@pytest.mark.parametrize("rotation", [np.zeros((3, 3)), -FRONT, FRONT * np.nan])
def test_invalid_rotation_rejected_before_scene_changes(rotation):
    scene, camera = SimpleNamespace(render=SimpleNamespace()), SimpleNamespace(data=SimpleNamespace())
    with pytest.raises(ValueError):
        configure_camera(scene, camera, 800, 600, K, rotation, T)
    assert not vars(scene.render) and not vars(camera.data)


def _manual_pixels(points, angles, t, fx, fy, cx, cy):
    """Independent scalar projection through the three extrinsic Euler rotations."""
    a, b, c = map(radians, angles)
    pixels = []
    for x, y, z in points:
        y, z = -y, -z
        y, z = y * cos(a) - z * sin(a), y * sin(a) + z * cos(a)
        x, z = x * cos(b) + z * sin(b), z * cos(b) - x * sin(b)
        x, y = x * cos(c) - y * sin(c), x * sin(c) + y * cos(c)
        pixels.append([cx + fx * (x + t[0]) / (z + t[2]), cy + fy * (y + t[1]) / (z + t[2])])
    return np.array(pixels)


def test_blender_reprojection(tmp_path):
    blender = os.environ.get("BLENDER_EXE") or shutil.which("blender") or ""
    if not Path(blender).is_file():
        pytest.skip("Set BLENDER_EXE to run the independent Blender camera check")
    cases, targets = [], []
    for w, h, fx, fy, center, angles, distance in [
        (1280, 720, 1140, 1140, None, (0, 0, 0), 5.2),
        (720, 1280, 1220, 1220, (335.4, 756.1), (15, 38, 22), 5.2),
        (1001, 703, 860, 860, (573.8, 303.0), (-19, -46, -33), 5.2),
        (701, 1003, 920, 945, (330.2, 480.7), (31, -4, 65), 5.2),
        (1280, 720, 640, 640, None, (3, 17, -8), 2.4),
        (1280, 720, 3100, 3100, None, (3, 17, -8), 34.0),
    ]:
        k = intrinsics(w, h, fx, center)
        k[1, 1] = fy
        r = Rotation.from_euler("xyz", angles, degrees=True).as_matrix() @ FRONT
        t = [0.12, -0.03, distance]
        cx, cy = center or (w / 2 - 0.5, h / 2 - 0.5)
        targets.append(_manual_pixels(POINTS, angles, t, fx, fy, cx, cy))
        np.testing.assert_allclose(project(POINTS, k, r, t), targets[-1], atol=1e-9, rtol=0)
        cases.append(dict(width=w, height=h, K=k.tolist(), R=r.tolist(), t=t))

    # Negative control uses a genuinely misconfigured Blender camera.
    wrong = K.copy()
    wrong[0, 2] += 0.5
    cases.append(dict(width=800, height=600, K=wrong.tolist(), R=FRONT.tolist(), t=T.tolist()))
    source = tmp_path / "cameras.json"
    result = tmp_path / "pixels.json"
    source.write_text(json.dumps(dict(points=POINTS.tolist(), cases=cases)), encoding="utf-8")
    run = subprocess.run([
        blender, "--background", "--factory-startup", "--python-exit-code", "1",
        "--python", str(Path(__file__).with_name("blender_camera_check.py")),
        "--", str(source), str(result),
    ], capture_output=True, encoding="utf-8", errors="replace", timeout=90)
    assert run.returncode == 0, run.stdout + run.stderr
    pixels = np.array(json.loads(result.read_text(encoding="utf-8")))
    assert pixels.shape == (len(cases), len(POINTS), 2)
    errors = np.linalg.norm(pixels[:-1] - targets, axis=2)
    print("Blender maximum errors (px)", errors.max(axis=1))
    assert errors.max() <= 0.25
    offset = pixels[-1] - project(POINTS, K, FRONT, T)
    np.testing.assert_allclose(offset[:, 0], 0.5, atol=0.001, rtol=0)
    assert np.linalg.norm(offset, axis=1).min() > 0.25
