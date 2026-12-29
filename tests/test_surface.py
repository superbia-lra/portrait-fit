import numpy as np
from scipy.spatial.transform import Rotation
from portrait_fit.camera import intrinsics, project
from portrait_fit.head import load_head

H = load_head()
K = intrinsics(800, 1000, 1780)
T = np.array([0., 0., 60.])
FRONT = np.diag([1., -1., -1.])


def camera(angle):
    return FRONT @ Rotation.from_euler("y", -angle, degrees=True).as_matrix()


def test_visibility_hides_far_eye_without_hiding_near_eye():
    from portrait_fit.surface import visible
    for angle, near, far in [(70, 263, 33), (-70, 33, 263)]:
        use = visible(H, H.V, K, camera(angle), T)
        marked = dict(zip(H.ids, use))
        assert marked[near] and not marked[far]
        assert marked[1]
    frontal = dict(zip(H.ids, visible(H, H.V, K, FRONT, T)))
    for i in [33, 263, 133, 362, 1, 4, 168, 61, 291]:
        assert frontal[i], i


def test_occlusion_depends_on_projected_depth():
    from portrait_fit.surface import clear_rays
    v = np.array([[0, 0, 10.], [20, 0, 10.], [0, 20, 10.]])
    q = np.array([[1, 1, 5.], [2, 6, 15.], [18, 18, 20.], [0, 0, 10.]])
    assert clear_rays(v, np.array([[0, 1, 2]]), q).tolist() == [True, False, True, True]
    # Perspective-correct interpolation of 1/z, not linear interpolation of z.
    v[2, 2] = 40
    assert not clear_rays(v, np.array([[0, 1, 2]]), np.array([[1., 10., 20.]]))[0]


def test_outline_contacts_are_on_actual_edges_and_follow_view():
    from portrait_fit.surface import contour_contacts
    contacts = []
    for angle in [0, 30, -30]:
        R = camera(angle)
        target = project(H.L, K, R, T)
        a, b, weights, mask = contour_contacts(H, H.V, K, R, T, target)
        assert (H.roles[mask] == "outline").all() and mask.sum() >= 8
        assert (weights[mask] >= 0).all() and (weights[mask] <= 1).all()
        assert ((a[mask] >= 0) & (b[mask] >= 0) & (a[mask] < len(H.V)) & (b[mask] < len(H.V))).all()
        contacts.append(a[mask].tolist())
        # Forehead and neck cannot be swapped into mandibular contacts.
        assert H.V[a[mask], 1].max() < 3 and H.V[a[mask], 1].min() > -12
    assert contacts[0] != contacts[1] != contacts[2]


def test_unavailable_observations_never_seed_outline():
    from portrait_fit.surface import contour_contacts
    target = project(H.L, K, FRONT, T)
    target[H.roles == "outline"] = np.nan
    assert not contour_contacts(H, H.V, K, FRONT, T, target)[3].any()


def test_final_contacts_clear_depth_at_the_actual_point_on_the_edge():
    from portrait_fit.surface import contour_contacts, clear_rays
    triangles = np.vstack([H.F[:, [0, 1, 2]], H.F[:, [0, 2, 3]]])
    for angle in (0, 30, 65, -45):
        R = camera(angle)
        def screen(V):
            return np.column_stack([project(V, K, R, T), V @ R[2] + T[2]])
        a, b, w, keep = contour_contacts(H, H.V, K, R, T, project(H.L, K, R, T))
        points = H.V[a] * (1-w[:, None]) + H.V[b] * w[:, None]
        ok = clear_rays(screen(H.V), triangles, screen(points[keep]), .10)
        assert ok.all(), H.ids[keep][~ok]


def test_outline_never_snaps_to_the_interior_of_eyes():
    from portrait_fit.surface import contour_contacts
    for angle in (30, 0, 45, -30, -55):
        R = camera(angle)
        a, b, w, keep = contour_contacts(H, H.V, K, R, T, project(H.L, K, R, T))
        xyz = (H.V[a] * (1-w[:, None]) + H.V[b] * w[:, None])[keep]
        assert np.linalg.norm(xyz[:, None, :]-H.eyes, axis=2).min() > H.eye_radius


def test_high_yaw_upper_cheek_has_no_ear_fold_correspondence():
    from portrait_fit.surface import contour_contacts
    for angle in (65, -65, 90, -90):
        R = camera(angle)
        *_, keep = contour_contacts(H, H.V, K, R, T, project(H.L, K, R, T))
        assert not set(H.ids[keep]).intersection({127,356,234,454,93,323,132,361})

