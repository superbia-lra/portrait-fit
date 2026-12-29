"""A conditioned cheek-to-mouth transition is a pose prior, never a measurement."""
import numpy as np
import pytest

from portrait_fit import soft, motion, tissue_guard
from portrait_fit.head import load_head
from test_detail import fixture


def frame(*, smile=.96, side=0., yaw=8.):
    h=load_head()
    rows,beta,views=fixture(h,np.zeros_like(h.L),(yaw,),expr=[.1,smile,0.,0.,0.])
    row,v=rows[0],views[0]
    for i in (61,78):
        row["xy"][i][1]+=side
    return h,beta,v,row


def test_raised_corners_support_an_editable_static_transition_only():
    h,beta,v,row=frame()
    original=h.V.copy()
    layer=soft.pose(h,beta,v,row)
    assert layer and layer["signals"]["transition"]["kind"]=="pose_prior"
    d=motion.offset(h,{"motion":layer})
    assert d[:,2].max()>.046 and d[:,2].min()<-.009
    assert np.count_nonzero(d[:,2]) > 45
    assert not np.any(d[h.tri[np.isin(h.roles,("nose","bridge","lid","lip","corner"))]])
    assert not d[h.V[:,2]<5.].any()
    assert tissue_guard.safe_step(h,beta,d,[v["expression"]])
    assert not soft.offset(h,{}).any() and np.array_equal(original,h.V)
    assert "motion" not in v


@pytest.mark.parametrize("case",["rest","one_side","turned","nose","mouth","cheek","eyes","sparse"])
def test_transition_requires_agreement_and_unmasked_measurements(case):
    h,beta,v,row=frame(smile=.0 if case=="rest" else .94,
                       side=14 if case=="one_side" else 0.,yaw=43. if case=="turned" else 6.)
    if case in ("nose","mouth","cheek","eyes"):
        row["weights"][dict(nose=129,mouth=291,cheek=205,eyes=33)[case]]=0.
    if case=="sparse":
        row["source"]="manual_sparse"
    layer=soft.pose(h,beta,v,row)
    assert not layer or "transition" not in layer["signals"]

