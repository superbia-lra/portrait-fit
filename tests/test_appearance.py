import numpy as np
from portrait_fit.head import load_head
from portrait_fit.camera import intrinsics, project

H = load_head()


def examples():
    v=dict(K=intrinsics(800,950,1720),R=np.diag([1.,-1.,-1.]), t=[0.,0.,72.],index=0,
           expression=np.array([0.,0.,0.,.3,0]),yaw=0.)
    mask=H.roles=="brow"
    xy=np.zeros((478,2))
    w=np.zeros(478)
    xy[H.ids[mask]]=project((H.L+H.dEL[3]*.3)[mask],v["K"],v["R"],v["t"])
    w[H.ids[mask]]=1.
    return v, dict(xy=xy, weights=w, group="s")


def test_lift_uses_front_hit_and_removes_expression():
    from portrait_fit.appearance import intersect
    tri=np.arange(6).reshape(2,3)
    screen=np.array([[0.,0.,100.],[10.,0.,100.],[0.,10.,100.],
                     [0.,0.,10.],[10.,0.,10.],[0.,10.,20.]])
    neutral=screen.copy()
    neutral[3:,1]+=3.
    p=intersect(tri, screen, neutral, [[1.,5.],[0.,15.]])
    np.testing.assert_allclose(p[0],[1.3333333333,6.3333333333,13.3333333333],atol=.00001)
    assert np.isnan(p[1]).all()


def test_measured_brows_are_symmetric_mesh_and_not_shape_evidence():
    from portrait_fit.appearance import brows
    view,r=examples()
    frozen=H.V.copy()
    result=brows(H,np.zeros(len(H.dV)),[view],[r])
    V,F=result["V"],result["F"]
    assert V.shape[1]==3 and F.shape[1]==3 and F.max()<len(V) and F.min()>=0
    assert 0.7 < V[:,1].min() < V[:,1].max() < 3.4
    assert V[:,2].min()>4.8 and V[:,2].max()<9
    assert abs(V[:,0].mean())<1e-6
    assert result["views"]==1
    assert np.array_equal(H.V,frozen)


def test_no_brows_when_reference_hidden_or_oblique_only():
    from portrait_fit.appearance import brows
    v,r=examples()
    r["weights"][:]=0.
    assert brows(H,np.zeros(len(H.dV)),[v],[r]) is None
    v,r=examples()
    v["yaw"]=84.
    assert brows(H,np.zeros(len(H.dV)),[v],[r]) is None


def test_independent_appearance_preview_renders_in_color(tmp_path):
    from portrait_fit.appearance import brows
    from portrait_fit.raster import render
    v,r=examples()
    beta=np.zeros(len(H.dV))
    B=brows(H,beta,[v],[r])
    assert render(H,beta,v,[0.,0.,950.],320,brows=B)!=render(H,beta,v,[0.,0.,950.],320)

