"""Every named exclusion must reach the actual fit, not just the detector graph."""
import numpy as np
import pytest

from portrait_fit.head import load_head
from portrait_fit.observe import _regions, _exclusions
from portrait_fit.fit import _read


@pytest.mark.parametrize("region,roles", [
    ("nose", ["bridge","nose"]), ("chin", ["chin"]), ("eyes", ["corner","lid"]),
    ("mouth", ["lip"]), ("brows", ["brow"]), ("oval", ["outline"]),
    ("cheeks", ["cheek"]), ("forehead", ["forehead"]),
])
def test_exclusions_reach_solver(region, roles):
    h = load_head()
    excluded = _exclusions([region],_regions())
    weights = np.ones(478)
    weights[list(excluded)]=0
    xy = np.ones((478,2))
    xy[np.array(list(excluded)),:] = 1.e8
    p,w = _read(dict(xy=xy,weights=weights),h,np.arange(len(h.ids)))
    blocked = np.isin(h.roles,roles)
    assert not w[blocked].any(), h.ids[blocked & (w>0)]
    assert np.isnan(p[blocked]).all()
    assert np.isfinite(p[~blocked]).any()

