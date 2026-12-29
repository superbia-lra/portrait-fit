"""Pinned, optional MediaPipe model. Only the explicit setup command may fetch it."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

MODEL = "selfie-multiclass-v1.tflite"
MODEL_SHA = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite"


def verify(data):
    if sha256(data).hexdigest() != MODEL_SHA:
        raise ValueError("人像分割模型摘要不符，未加载。请核对运行目录的 assets")
    return data


def prepare(lab, source=None, *, offline=False, check=False):
    folder = Path(lab).resolve()/"assets"
    path = folder/MODEL
    if path.resolve() != path or path.is_symlink():
        raise ValueError("分割资源路径发生了重定向，请检查运行目录")
    if path.exists():
        verify(path.read_bytes())
        return path
    if check:
        raise FileNotFoundError("尚未配置可选的人像分割资源")
    if source:
        raw = Path(source).read_bytes()
    elif offline:
        raise FileNotFoundError("离线安装请使用 --segmenter 指定本地模型")
    else:
        with urlopen(MODEL_URL, timeout=120) as response:
            raw = response.read(17000000)
    verify(raw)
    folder.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as fp:
        fp.write(raw)
    return path
