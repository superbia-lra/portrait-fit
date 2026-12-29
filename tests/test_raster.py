from portrait_fit.camera import project, intrinsics
from portrait_fit.head import load_head
import cv2
import numpy as np

H = load_head()


def view():
    return dict(K=intrinsics(900, 1200, 1910, [424.5, 603.5]), R=np.diag([1.,-1.,-1.]),
                t=[0.,0.,73.], expression=np.zeros(len(H.dE)))


def test_pixel_centers_off_axis_unscaled_and_cropped():
    from portrait_fit.raster import crop_camera, in_crop
    v = view()
    pts = H.L
    xy = project(pts, v["K"], v["R"], v["t"])
    crop = (89.25, 117., 750.)
    K2 = crop_camera(v["K"], crop, 401)
    np.testing.assert_allclose(project(pts, K2, v["R"], v["t"]),
                               (xy + .5 - np.array(crop[:2])) * 401 / 750 - .5, atol=1e-8)
    np.testing.assert_allclose(in_crop(xy, crop, 401), project(pts, K2, v["R"], v["t"]))
    np.testing.assert_allclose(in_crop([[299.5,319.5]], (100.,20.,400.), 200), [[99.5,149.5]])


def test_gray_render_is_3d_and_does_not_use_the_reference_pixels():
    from portrait_fit.raster import render
    v = view()
    b = np.zeros(len(H.dV))
    crop = (0.,130.,900.)
    im = cv2.imdecode(np.frombuffer(render(H,b,v,crop,320),np.uint8),cv2.IMREAD_UNCHANGED)
    assert im.shape == (320,320,4)
    assert im[0,0,3] == 0 and im[160,151,3] == 255
    assert np.count_nonzero(im[:,:,3]) > 14000
    assert np.std(im[:,:,1][im[:,:,3] == 255]) > 12
    b[H.shape_names.index("nose_width")] = 1.8
    im2 = cv2.imdecode(np.frombuffer(render(H,b,v,crop,320),np.uint8),cv2.IMREAD_UNCHANGED)
    assert np.count_nonzero(im2 != im) > 1200
    assert np.array_equal(im2[:25], im[:25])


def test_nearest_surface_wins_in_either_order():
    from portrait_fit.raster import rasterize
    v = np.array([[1.,1.,10.],[1.,25.,10.],[25.,1.,10.],
                  [2.,2.,4.],[2.,20.,4.],[20.,2.,4.]])
    tri = np.arange(6).reshape(2,3)
    for order in (tri, tri[::-1]):
        z, normal, mat = rasterize(v,order,np.tile([0.,0.,-1.],(6,1)),
                                   np.array([0,0,0,1,1,1]),28)
        assert z[6,6] == 4 and mat[6,6] == 1
        assert z[2,22] == 10 and mat[2,22] == 0
        assert z[26,26] == 0


def test_preview_subdivision_is_symmetric_connected_and_does_not_change_source():
    from portrait_fit.raster import subdivide
    original = H.V.copy()
    vertices, faces = subdivide(H.V, H.F)
    assert np.array_equal(original,H.V)
    assert len(faces) == 4*len(H.F)
    assert len(vertices) == len(H.V)+3*len(H.F)
    assert np.isfinite(vertices).all() and faces.max() == len(vertices)-1
    assert np.allclose(vertices[:,0].mean(),0.,atol=2.e-5)
    assert np.linalg.norm(H.anchors(vertices[:len(H.V)]) - H.L, axis=1).max() < .31

