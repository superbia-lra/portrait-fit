"""Surface transitions use neighbouring tissue evidence and fixed rim attachments."""
import numpy as np

from portrait_fit import link_basis, link_skin
from portrait_fit.head import load_head
from portrait_fit.detail_guard import _LIDS, _LIPS, _LIP_BORDERS


def test_share_strain_between_supported_actions_only():
    h = load_head()
    d = link_basis.directions(h,np.zeros(len(h.dV)),h.V)
    parts=dict(eyes=.75*d["lower.R"],cheek=.65*d["malar.R"]+.61*d["buccal.R"],
               mouth=.66*d["rise.R"],fold=.52*d["alar.R"])
    old = {k:v.copy() for k,v in parts.items()}
    measured = dict.fromkeys(("lower.R","malar.R","buccal.R","rise.R","alar.R"),.6)
    assert link_skin.adjust(h,h.V,parts,{}) is None
    assert link_skin.adjust(h,h.V,{"eyes":parts["eyes"]},measured) is None
    values,note = link_skin.adjust(h,h.V,parts,measured)
    assert note["after"]<note["before"] and 0.<note["peak_mm"]<=.42
    assert all("L" not in key for key in note["bands"])
    fixed = [i for line in (*_LIPS,*_LIP_BORDERS,*_LIDS[0],*_LIDS[1]) for i in line]
    for k in parts:
        assert np.array_equal(parts[k],old[k])
        assert np.array_equal(parts[k][fixed],values[k][fixed])
        assert np.array_equal(h.anchors(parts[k]),h.anchors(values[k]))
        assert not values[k][h.V[:,0]>.1].any()
    assert np.max(np.abs(sum(values.values())-sum(parts.values())))>1.e-4


def test_missing_side_or_disconnected_modes_cannot_bridge():
    h = load_head()
    d = link_basis.directions(h,np.zeros(len(h.dV)),h.V)
    parts = dict(eyes=d["lower.L"],cheek=d["malar.R"])
    assert link_skin.adjust(h,h.V,parts,{"lower.L":.8,"malar.R":.65}) is None
