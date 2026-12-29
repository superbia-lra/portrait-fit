"""Two independent Blender cold opens plus a saved user-style copy."""
import json
import subprocess
import numpy as np
import pytest
from portrait_fit.manual import extract
from portrait_fit.scene import stage_scene
from portrait_fit.store import digest
from test_scene import BLENDER, example


@pytest.mark.skipif(not BLENDER.is_file(),reason="Set BLENDER_EXE to a working Blender")
def test_real_edit_layer_survives_camera_switch_and_rebuild(tmp_path):
    base=tmp_path/"source"
    base.mkdir()
    copy=tmp_path/"edit.blend"
    h,beta,views,rows=example()
    j=int(h.tri[np.where(h.ids==159)[0][0],0])
    layer=np.zeros_like(h.V)
    layer[j,1]=.004
    stage_scene(base,h,beta,views,rows,"edits",BLENDER,resolution=160,manual=layer)
    before=digest(base/"head.blend")
    edits=tmp_path/"make_copy.py"
    edits.write_text("""
from pathlib import Path
import sys,bpy
a,b,j = sys.argv[sys.argv.index("--")+1:]
bpy.ops.wm.open_mainfile(filepath=a,load_ui=False,use_scripts=False)
obj=bpy.data.objects['Head · 中性头模']
obj.data.shape_keys.key_blocks['Edit · 手动修形'].data[int(j)].co.z+=.005
obj.data.shape_keys.key_blocks['Shape · jaw_width'].value=.18
obj.data.shape_keys.update_tag()
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=b,compress=True)
""",encoding="utf8")
    subprocess.run([str(BLENDER),"--background","--factory-startup","--disable-autoexec",
                    "--python-exit-code","1","--python",str(edits),"--",str(base/"head.blend"),str(copy),str(j)],
                   capture_output=True,timeout=90,check=True)
    actual,adjust=extract(base,copy,BLENDER,timeout=90)
    expected=layer.copy()
    expected[j,1]+=.005
    np.testing.assert_allclose(actual,expected,atol=2e-6)
    assert (adjust!=0).sum()==1 and abs(adjust[h.shape_names.index("jaw_width")]-.18)<1e-5
    final=tmp_path/"saved"
    final.mkdir()
    stage_scene(final,h,beta+adjust,views,rows,"edited",BLENDER,resolution=160,manual=actual)
    with np.load(final/"scene-data"/"geometry.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["manual"],actual)
    assert json.loads((final/"scene-data"/"scene.json").read_text(encoding="utf8"))["manual_mask"]==[j]
    assert json.loads((final/"reopen.json").read_text(encoding="utf8"))["max_projection_error_px"]<.25
    assert digest(base/"head.blend")==before
    with pytest.raises(ValueError):
        extract(final,copy,BLENDER,timeout=90)

