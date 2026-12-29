"""Exercise the real CC0 bundle and its localization on the personal cage."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from portrait_fit import link_basis
from portrait_fit.detail_guard import _LIDS, _LIPS
from portrait_fit.head import load_head


@pytest.fixture(scope="module")
def h():
    return load_head()


def test_units_are_pinned_and_cannot_load_a_different_cage(h, tmp_path):
    units = link_basis.load_units(h)
    assert len(units) == 16 and units["eyeSquintLeft"].shape == h.V.shape
    with pytest.raises(ValueError):
        link_basis.load_units(replace(h, fingerprint="x"))
    path = tmp_path / "units.npz"
    path.write_bytes(Path(link_basis.FILE).read_bytes() + b"changed")
    with pytest.raises(ValueError):
        link_basis.load_units(h, path)


def test_support_sign_limits_and_eye_and_lip_isolation(h):
    d = link_basis.directions(h, np.zeros(len(h.dV)), h.V)
    assert set(d) == {"upperLip","lowerLip"} | {mode + "." + side for side in ("R","L")
                      for mode in ("upper","lower","malar","buccal","alar","rise","width")}
    for key, field in d.items():
        part, _, side = key.partition(".")
        assert field.shape == h.V.shape and np.isfinite(field).all()
        assert 0.035 < np.max(np.linalg.norm(field,axis=1)) <= .16
        opposite = h.V[:,0] > .1 if side == "R" else h.V[:,0] < -.1
        if side: assert not field[opposite].any()
        assert not field[h.V[:,2] < -1.].any()
        if part not in ("rise","width"):
            assert not field[_LIPS[0] + _LIPS[1]].any()
        for top, bottom in _LIDS:
            if part != "upper":
                assert not field[top].any()
            if part != "lower":
                assert not field[bottom].any()
    for mode, ids in (("upper", (159,386)), ("lower", (145,374)),
                      ("malar", (118,347)), ("buccal", (205,425)),
                      ("alar", (129,358)), ("rise", (61,291)), ("width", (78,308))):
        for side, i in zip(("R","L"),ids):
            anchor = h.anchors(d[mode+"."+side])[h.ids == i][0]
            observed = anchor[0] * (-1 if side == "R" else 1) if mode=="width" else anchor[1]
            assert observed > .015, (mode,side,anchor)


def test_support_tracks_the_individual_surface(h):
    a, b = np.zeros(len(h.dV)), np.full(len(h.dV), .16)
    old = link_basis.directions(h,a,h.V)
    new = link_basis.directions(h,b,h.deform(b))
    for name in old:
        assert np.max(np.abs(new[name] - old[name])) > 1.e-6, name
