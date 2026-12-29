"""A morphology report explains signed differences. It must not change any model."""
import json
from pathlib import Path

import numpy as np
import pytest

from portrait_fit import cli, store, traits
from test_tissue_workflow import begin, no_raster


def test_dimensionless_ratios_cancel_roll_scale_and_translation():
    xy={33:[0,0],263:[100,0],133:[30,0],362:[70,0],61:[27,65],291:[73,65],
        0:[50,57],13:[50,64],14:[50,67],17:[50,72],168:[50,2],
        205:[17,54],425:[83,54],159:[16,-4],145:[16,3],386:[83,-6],374:[83,3]}
    for a in (0.,.91,2.4):
        r=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        z=traits.ratios({k: np.asarray(v)@r*2.1+24 for k,v in xy.items()})
        for key,value in dict(inner=40, mouth=46, lip=12, cheek_drop=52, lower=66, slit=3,eyes=8).items():
            assert z[key]==pytest.approx(value)
        assert 'alar' not in z
    assert traits.ratios({33:np.zeros(2),263:np.zeros(2)})=={}
    assert traits.ratios({33:np.zeros(2),263:np.ones(2)*np.nan})=={}


def row(i,group,photo=40,generic=44,base=45,fixed=42,snapshot=41):
    return dict(id=f"P{i:02d}",group=group,photo=photo,generic=generic,base=base,
                fixed=fixed,snapshot=snapshot)


def test_unequal_bursts_unknowns_and_opposite_signs():
    views=[row(i,"a") for i in range(1,8)]+[row(9,"b",photo=36),row(10,"unknown",photo=66)]
    report=traits.compare(views)
    assert report["known"]==2 and report["used"]==8 and report["mean"]["photo"]==38
    assert report["direction"]=="matching" and report["residual"]=="high"
    assert report["mean"]["fixed"]==42 and report["mean"]["snapshot"]==41
    assert traits.compare([row(1,"a"),row(2,"a")])["direction"]=="weak"
    assert traits.compare([row(1,"unknown"),row(2,"a")])["residual"]=="weak"
    assert traits.compare([row(1,"a"),row(2,"b",photo=51)])["direction"]=="mixed"
    assert traits.compare([row(1,"a",fixed=46),row(2,"b",fixed=48)])["direction"]=="opposite"
    assert traits.compare([])["direction"]=="missing"


def test_report_is_sanitized_and_does_not_mutate_archive(tmp_path,monkeypatch):
    p,version=begin(tmp_path,monkeypatch,v02=False)
    hashes=lambda:{f.relative_to(p):store.digest(f) for f in p.rglob('*') if f.is_file()}
    original=hashes()
    with pytest.raises(ValueError):
        traits.write(p,p/"forbidden",version=version.name)
    args=cli._parse(["traits","--project",str(p),"--version",version.name,"--out",str(tmp_path/"study")])
    monkeypatch.setattr(cli,"_active_lab",lambda *a:True)
    result=cli._dispatch(args,None,None)
    assert result["version"]==version.name
    page=Path(result["report"]).read_text(encoding="utf8")
    data=json.loads((tmp_path/"study"/"traits.json").read_text(encoding="utf8"))
    assert len(data["traits"])>=10 and data["attempted"]==3
    assert result["measured"]>0
    assert all(key not in page+str(data) for key in (str(p),"photo0.jpg","sha256","<script"))
    assert "眼角" in page and "快照" in page and "下颊" in page and "拍摄组" in page
    with pytest.raises(FileExistsError):
        traits.write(p,tmp_path/"study")
    assert hashes()==original


def test_table_does_not_disclose_group_names():
    data=traits.analyze([row(1,"<script>test</script>"),row(2,"b")],"inner")
    assert "<script>" not in str(data) and data["values"][0]["group"]=="G01"
    assert data["direction"]=="matching"

