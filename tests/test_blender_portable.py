"""An actual isolated Blender run must leave an installed package upgradeable."""
from pathlib import Path
import shutil
import tempfile

import pytest
from portrait_fit import manual, scene
from portrait_fit.store import digest
from test_link_scene import linked
from test_scene import BLENDER


@pytest.mark.skipif(not BLENDER.is_file(), reason="Blender unavailable")
def test_standalone_build_reopen_and_capture_leave_no_files(monkeypatch):
    # Keep paths short enough for embedded Python in Blender on Windows.
    with tempfile.TemporaryDirectory(prefix="pf-code-") as temp:
        root = Path(temp).resolve()
        scripts = root / "scripts" / "portrait_fit"
        scripts.mkdir(parents=True)
        for f in Path(scene.__file__).parent.glob("*.py"):
            shutil.copyfile(f, scripts / f.name)
        def snapshot():
            return {f.relative_to(scripts):digest(f) if f.is_file() else None
                    for f in scripts.rglob("*")}
        before = snapshot()
        monkeypatch.setattr(scene, "__file__", str(scripts / "scene.py"))
        monkeypatch.setattr(manual, "__file__", str(scripts / "manual.py"))
        monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
        monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
        out = root / "build"
        out.mkdir()
        h, beta, views, rows, options = linked()
        scene.stage_scene(out, h, beta, views, rows, "cache", BLENDER, resolution=96, **options)
        after_build = snapshot()
        work = root / "working.blend"
        shutil.copyfile(out / "head.blend", work)
        manual.extract(out, work, BLENDER, timeout=90)
        assert snapshot() == after_build == before
