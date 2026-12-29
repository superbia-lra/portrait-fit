"""The expression overlay is optional, typed, static and strictly per photograph."""
from copy import deepcopy
import json
import numpy as np
import pytest
from portrait_fit.head import load_head
from portrait_fit import linkage

@pytest.fixture(scope='module')
def h():
    return load_head()

def layer(h):
    return dict(schema='linkage-1',topology=h.fingerprint,parts=dict(
        eyes=dict(indices=[37,49],offsets=[[0.,.01,0.],[0.,.03,0.]]),
        cheek=dict(indices=[49],offsets=[[.02,-.01,0.]])))

def test_roundtrip_and_absence(h):
    v={'linkage':layer(h)}
    assert not linkage.offset(h,{}).any()
    assert list(linkage.components(h,v))==['eyes','cheek']
    assert np.allclose(linkage.offset(h,v)[49],[.02,.02,0])
    u=linkage.pack(h,linkage.components(h,v))
    assert json.loads(json.dumps(u,allow_nan=False))==v['linkage']

@pytest.mark.parametrize('kind',['empty','area','stale','duplicate','overflow','bool','float','text','nan','oversize','wrong','sum','unknown','orphan'])
def test_malformed(h,kind):
    data=layer(h)
    e=data['parts']['eyes']
    if kind=='empty':data['parts']={}
    if kind=='area':data['parts']['jaw']=e
    if kind=='stale':data['topology']='other'
    if kind=='duplicate':e['indices']=[37,37]
    if kind=='overflow':e['indices']=[-1,49]
    if kind=='bool':e['indices']=[True,49]
    if kind=='float':e['indices']=[1.,49.]
    if kind=='text':e['offsets'][0][1]='0.01'
    if kind=='nan':e['offsets'][0][2]=float('nan')
    if kind=='oversize':e['offsets'][0][0]=.21
    if kind=='wrong':e['indices']=[37]
    if kind=='sum':
        e['offsets'][1][1]=.16
        data['parts']['cheek']['offsets'][0][1]=.08
    if kind=='unknown':data['schema']='linkage-2'
    if kind=='orphan':data['notes']='private'
    with pytest.raises(ValueError):linkage.offset(h,{'linkage':data})

def test_legacy_and_new_results_are_distinct(h):
    result=dict(views=[{'index':0}])
    linkage.validate(h,result)
    result['views'][0]['linkage']=layer(h)
    with pytest.raises(ValueError):linkage.validate(h,result)
    result['linkage']={'schema':'linkage-1','applied':True,'views':[]}
    with pytest.raises(ValueError):linkage.validate(h,result)

def test_cancelled_excess_is_unsafe_at_partial_settings(h):
    d = np.zeros_like(h.V)
    d[877,2] = .11
    with pytest.raises(ValueError):
        linkage.pack(h,dict(eyes=d,cheek=d,mouth=-d))
