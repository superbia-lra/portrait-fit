"""Blend measured actions in the intervening skin of this posed head.

Smooth only the *displacement*, not the sculpture. All measured attachments,
margins and other regions are hard constraints. This is a geometric continuity
prior; it cannot recover muscle forces, unseen folds or wrinkle depth.
"""
import numpy as np
from scipy.sparse import csr_matrix

from .detail_guard import _LIDS, _LIPS, _LIP_BORDERS
from .link_basis import _FOLD, _normals
from .mimic import _band


def _peak(d):
    return float(np.linalg.norm(d,axis=1).max())


def adjust(h,base,parts,coefficients):
    if len(parts)<2:
        return None
    a,b = h.F.ravel(),np.roll(h.F,-1,axis=1).ravel()
    distance = np.maximum(1.e-5,np.linalg.norm(base[a]-base[b],axis=1))
    graph = csr_matrix((distance,(a,b)),shape=(len(base),)*2)
    masks = {r:np.zeros(len(base)) for r in parts}
    bands = []
    for i,side in enumerate(("R","L")):
        present = {k.partition(".")[0] for k,x in coefficients.items()
                   if x and k.endswith("."+side)}
        hemisphere = np.clip((-1. if i==0 else 1.)*base[:,0]/1.32,0.,1.)
        if {"eyes","cheek"}<=parts.keys() and {"lower","malar"}<=present:
            w = _band(graph,_LIDS[i][1][2:-2],3.36)*hemisphere
            for key in ("eyes","cheek"):
                masks[key] = np.maximum(masks[key],w)
            bands.append("orbital."+side)
        if "fold" in parts and "alar" in present:
            neighbours = []
            if "cheek" in parts and present & {"malar","buccal"}:
                neighbours.append("cheek")
            if "mouth" in parts and (present & {"rise","width"} or "upperLip" in coefficients):
                neighbours.append("mouth")
            if neighbours:
                w = _band(graph,_FOLD[i],1.83)*hemisphere
                for key in ["fold",*neighbours]:
                    masks[key] = np.maximum(masks[key],w)
                bands.append("nasolabial."+side)
    if not bands:
        return None
    fixed = np.zeros(len(base),bool)
    fixed[h.tri] = True
    for line in (*_LIPS,*_LIP_BORDERS,*_LIDS[0],*_LIDS[1]):
        fixed[line] = True
    normal = _normals(h,base)
    conductance = 1./distance
    average = csr_matrix((conductance/np.bincount(a,conductance)[a],(a,b)),shape=graph.shape)

    def cost(d):
        return float(np.sum(conductance*np.sum((d[a]-d[b])**2,axis=1)))

    proposed = dict(parts)
    for region,w in masks.items():
        w[fixed] = 0.
        if not w.any():
            continue
        source = parts[region]
        value = source
        # Screened Jacobi steps on tangential displacement, with fidelity
        # to the unsmoothed action. Never move the neutral landmarks.
        for _ in range(5):
            shift = average@value-source
            shift -= normal*np.sum(shift*normal,axis=1,keepdims=True)
            value = source + .78*w[:,None]*shift
        proposed[region] = value
    old,new = sum(parts.values()),sum(proposed.values())
    peak = _peak(new-old)
    if peak<1.e-5:
        return None
    if peak>.0419:
        proposed = {k:d+.0419/peak*(proposed[k]-d) for k,d in parts.items()}
        new = sum(proposed.values())
    before,after = cost(old),cost(new)
    if after>=before or not np.array_equal(h.anchors(old),h.anchors(new)):
        return None
    return proposed,dict(bands=bands,before=before,after=after,peak_mm=10.*_peak(new-old))
