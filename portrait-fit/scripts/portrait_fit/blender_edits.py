"""Background reader for an explicit, trusted Portrait Fit working copy."""
import json
from pathlib import Path
import sys
import bpy
import numpy as np

# Blender starts a separate interpreter and can ignore the caller's -B.
# An installed Skill must remain byte-for-byte upgradeable after any run.
if __name__ == "__main__":
    sys.dont_write_bytecode = True

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from portrait_fit.blender_scene import (BASE, DETAIL, HEAD, MANUAL, NEUTRAL, RESET,
                                        _basis, _fixed_keys, _local_keys, _match, _positions, _require,
                                        _tissue_keys, _validate_tissue, _volume_keys, studio)
from portrait_fit.store import digest


def read(source, edited, output):
    data=Path(source)
    meta=json.loads((data/"scene.json").read_text(encoding="utf8"))
    _require(digest(data/"geometry.npz")==meta["geometry_sha256"],"Source geometry changed")
    with np.load(data/"geometry.npz",allow_pickle=False) as pack:
        geo=dict(pack)
    bpy.ops.wm.open_mainfile(filepath=str(edited),load_ui=False,use_scripts=False)
    scene=bpy.data.scenes[NEUTRAL]
    _require(scene["run_id"]==meta["run_id"] and scene["fingerprint"]==meta["fingerprint"]
             and scene["scene_sha256"]==digest(data/"scene.json"),"Different source or topology")
    _require(not bpy.data.libraries and not bpy.data.texts and not bpy.data.actions,"Non-static file")
    obj=scene.objects[HEAD]
    _match(np.array(obj.matrix_world),np.eye(4),"Transformed object")
    _require(len(obj.modifiers)==1 and obj.modifiers[0].type=="SUBSURF","Unsupported modifier stack")
    _require(np.array_equal([list(p.vertices) for p in obj.data.polygons],geo["F"]),"Changed topology")
    keys=obj.data.shape_keys.key_blocks
    _require(obj.data.shape_keys.use_relative and not obj.data.shape_keys.animation_data,
             "Unsupported shape key mode")
    _require(meta.get("has_detail",False)==("detail" in geo),"Missing or unexpected detail")
    _validate_tissue(geo, meta)
    expected=_fixed_keys(geo,meta)
    _require(len(keys)==len(expected)+1 and set(keys.keys())=={name for name,_ in expected}|{MANUAL},
             "Missing or additional shape keys")
    for k in keys:
        _require(k.relative_key==keys[BASE] and not k.mute and not k.vertex_group,"Changed key basis")
    for name,coords in expected:
        _match(_positions(keys[name].data),studio.xyz(coords),"Changed basis or delta "+name)
        if name in (RESET,DETAIL) or name.startswith("Expr"):
            _match(keys[name].value,0.,"Reset, detail comparison or expression active")
    _match(keys[MANUAL].value,1.,"Set Edit to one")
    edit = _positions(keys[MANUAL].data)
    delta = edit.astype(float) - _positions(keys[BASE].data)
    # Blender stores coordinates in float32. Preserve untouched components of
    # the original numeric layer exactly across successive manual branches.
    original = studio.xyz(_basis(geo, meta) + geo["manual"]).astype(np.float32)
    manual = np.where((edit != original)[:, [0, 2, 1]],
                      delta[:, [0, 2, 1]] * [1., 1., -1.], geo["manual"])
    for name,field in _local_keys(geo):
        amount=keys[name].value
        _require(0.<=amount<=1.,"Local reduction outside its range")
        manual-=amount*field
    for name, field in _tissue_keys(geo, meta):
        amount = keys[name].value
        _require(0. <= amount <= 1., "Tissue fraction outside its range")
        manual += (amount - 1.) * field
    for name, field in _volume_keys(geo, meta):
        amount = keys[name].value
        _require(-1. <= amount <= 1., "Volume amount outside its range")
        manual += amount * field
    adjust=np.array([keys["Shape · "+label].value for label in meta["shape_names"]])
    with Path(output).open("xb") as fp:
        np.savez_compressed(fp,manual=manual,adjust=adjust)


if __name__=="__main__":
    read(*sys.argv[sys.argv.index("--")+1:])

