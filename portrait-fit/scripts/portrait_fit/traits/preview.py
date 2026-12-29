"""Blender-only helper. Write the candidate to an unused temporary path."""
import sys
from pathlib import Path
import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from portrait_fit import store
from portrait_fit.blender_scene import HEAD, MANUAL, NEUTRAL, studio


def main():
    source,data,out,digest=sys.argv[sys.argv.index("--")+1:]
    if Path(out).exists() or store.digest(source)!=digest:
        raise ValueError("Unexpected input or destination")
    bpy.ops.wm.open_mainfile(filepath=source,load_ui=False,use_scripts=False)
    obj=bpy.data.scenes[NEUTRAL].objects[HEAD]
    key=obj.data.shape_keys.key_blocks[MANUAL]
    d=np.load(data,allow_pickle=False)
    if (key.value!=1 or d.shape!=(len(key.data),3) or not np.isfinite(d).all() or
            np.max(np.abs(d))>.0850001):
        raise ValueError("Unexpected correction")
    pos=np.empty(d.shape,dtype=np.float32)
    key.data.foreach_get("co",pos.ravel())
    key.data.foreach_set("co",(pos+studio.xyz(d)).astype(np.float32).ravel())
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=out,compress=True,relative_remap=False)


if __name__=="__main__":
    main()

