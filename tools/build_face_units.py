"""Rebuild a numeric-only subset of the upstream CC0 Face Units on the mh-head-01 cage."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'portrait-fit/scripts'))
from tools.build_head import mesh
from portrait_fit.head import load_head

PIN = "8f35dc2df1c4062fd2fae86734f9705de50c0c2b"
NAMES = [mode+side for mode in ("eyeSquint", "eyeBlink", "eyeWide", "cheekSquint",
         "mouthSmile", "mouthStretch", "noseSneer", "mouthUpperUp") for side in ("Left","Right")]


def blob(b):
    return hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()


def build(source, folder, out):
    """Read CC0 targets directly. Match their upstream Git object IDs, not filenames."""
    assets = ROOT / "portrait-fit" / "assets"
    spec = json.loads((assets / "face_units_v1.json").read_text(encoding="utf-8"))
    if spec["version"] != PIN or set(spec["source_blobs"]) != set(NAMES):
        raise ValueError("Unexpected Face Units source manifest")
    by_hash = {value: key for key, value in spec["source_blobs"].items()}
    table = {}
    for path in folder.glob("*.target"):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 4_000_000:
            continue
        data = path.read_bytes()
        key = by_hash.get(blob(data))
        if key:
            table[key] = data.decode("ascii")
    missing = sorted(set(NAMES) - set(table))
    if missing:
        raise ValueError("Missing or changed upstream targets (use original LF line endings): " + ", ".join(missing))
    head = load_head()
    base = blob(source.read_bytes())
    assert base == "d26635e9326e3cca30778fd7b9c00062b03cce09"
    v, f, mapping = mesh(source)
    assert np.allclose(v, head.V, atol=1.e-6) and np.array_equal(f, head.F)
    rim = np.unique(f[(f >= len(mapping)).any(axis=1)])
    assert len(mapping) == 4305 and len(rim) == 289
    vectors = []
    for name in NAMES:
        d = np.zeros_like(head.V, dtype=np.float32)
        seen = set()
        for line in table[name].splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            i, *vals = line.split()
            idx = int(i)
            assert idx not in seen and len(vals) == 3
            seen.add(idx)
            if idx in mapping:
                d[mapping[idx]] = np.array(vals, float) * 10.
        d[rim] = 0.
        assert np.isfinite(d).all() and np.any(d)
        vectors.append(d)
    out.mkdir(exist_ok=True, parents=True)
    path = out/"face_units_v1.npz"
    np.savez_compressed(path, names=np.array(NAMES), offsets_cm=np.stack(vectors),
                        topology=np.array(head.fingerprint))
    link="https://github.com/naver/anny/tree/"+PIN+"/src/anny/data/faceunits01/targets/faceunits"
    meta = dict(schema="portrait-face-units-1",author="Mika Suominen",asset="Face Units",
                source=link, version=PIN, license="CC0-1.0",
                declaration="https://github.com/naver/anny/blob/"+PIN+"/README.md#license",
                base_blob=base, source_blobs=spec["source_blobs"], topology=head.fingerprint,
                transformation="Original index mapping to the head cage, centimetre scale x10, neck cap and boundary fixed.",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True)+"\n",encoding="utf8")
    if out.resolve() != assets.resolve():
        (out/"CC0-FaceUnits.txt").write_bytes((assets/"CC0-FaceUnits.txt").read_bytes())
    print(meta['sha256'], head.fingerprint, path.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, help="Original MakeHuman base.obj")
    p.add_argument("folder", type=Path, help="Anny faceunits directory containing the original .target files")
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    args=p.parse_args()
    if args.out.exists():
        p.error("Use a new output directory")
    build(args.source, args.folder, args.out)
