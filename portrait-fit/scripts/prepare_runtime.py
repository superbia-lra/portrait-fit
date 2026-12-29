"""Explicit one-time setup. This script never reads a portrait directory."""
import argparse
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen
import venv

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def venv_python(lab):
    return lab/"venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")


def _verify(data):
    if sha256(data).hexdigest()!=EXPECTED:
        raise ValueError("检测器 SHA-256 不符，请检查版本。未替换旧文件。")


def ensure_model(lab, source, *, offline):
    file = lab/"assets"/"face_landmarker.task"
    if file.exists():
        _verify(file.read_bytes())
        return file
    if source:
        blob=Path(source).read_bytes()
    elif offline:
        raise FileNotFoundError("未找到离线版 face_landmarker.task")
    else:
        with urlopen(URL,timeout=80) as response:
            blob=response.read(4000000)
    _verify(blob)
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open("xb") as fp:
        fp.write(blob)
    return file


def configure(root,lab,blender):
    path=root/"runtime.json"
    conf=dict(lab=str(lab.resolve()),blender=str(blender.resolve()))
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8-sig"))!=conf:
            raise FileExistsError("已有不同的 runtime.json，请核对配置。未覆盖。")
        return
    with path.open("x",encoding="utf8") as fp:
        json.dump(conf,fp,ensure_ascii=False,indent=2)
        fp.write("\n")


def blender_version(output):
    match=re.match(r"Blender (\d{1,3})\.(\d{1,3})(?:\.(\d{1,5}))?(?=\s|$)",output)
    if not match:
        return None, "未找到 Blender 或无法读取版本，请用 --blender 指定"
    version=tuple(map(int,match.groups(default="0")))
    text=".".join(map(str,version))
    if version < (4,3,0):
        return text, "Blender 版本过低，请使用 4.3.0 或更新版本"
    return text,None


def check(lab,blender):
    py=venv_python(lab)
    if not py.is_file() or not (lab/"venv"/"pyvenv.cfg").is_file():
        raise FileNotFoundError("缺少独立 Python 环境")
    if not blender or not blender.is_file():
        raise FileNotFoundError("未找到 Blender，请用 --blender 指定可执行文件")
    ensure_model(lab,None,offline=True)
    subprocess.run([str(py),"-I","-B","-c",
                    "import cv2, mediapipe, numpy, PIL, scipy, threadpoolctl; "
                    "from importlib.metadata import version; "
                    "print('Python runtime OK', version('mediapipe'), version('scipy')); "
                    "assert hasattr(cv2,'SIFT_create')"],check=True,timeout=90)
    info=subprocess.run([str(blender),"--version"],check=True,timeout=40,capture_output=True,
                        encoding="utf8",errors="replace").stdout
    version,problem=blender_version(info)
    if problem:
        raise ValueError(problem)
    print("Blender",version)


def main():
    parser=argparse.ArgumentParser(description="为 Portrait Fit 准备独立 Python 和已校验的检测器")
    parser.add_argument("--lab",type=Path,required=True,help="独立的运行目录")
    parser.add_argument("--blender",type=Path,help="Blender 可执行文件")
    parser.add_argument("--model",type=Path,help="本机已下载的 face_landmarker.task")
    parser.add_argument("--appearance",action="store_true",help="同时准备可选的头发与皮肤分割模型")
    parser.add_argument("--segmenter",type=Path,help="本机已有的 MediaPipe 多类人像分割模型")
    parser.add_argument("--wheels",type=Path,help="离线依赖目录，包含所有必要 wheel")
    parser.add_argument("--offline",action="store_true",help="不联网，仅使用已备好的资源")
    parser.add_argument("--check",action="store_true",help="仅读取并检查，不安装或写配置")
    parser.add_argument("--link-only",action="store_true",help="仅检查既有运行环境并创建本机配置")
    args=parser.parse_args()
    lab=args.lab.resolve()
    blender=args.blender or shutil.which("blender")
    if not blender or not Path(blender).is_file():
        parser.error("先指定 --blender 的完整可执行文件路径")
    blender=Path(blender).resolve()
    if lab==ROOT or lab.is_relative_to(ROOT):
        parser.error("运行目录必须放在 Skill 包之外")
    if args.appearance or args.segmenter:
        from portrait_fit.look_model import prepare
        location=prepare(lab,args.segmenter,offline=args.offline,check=args.check)
        print("已验证外观分割资源",location)
    if not args.check and not args.link_only:
        if sys.version_info[:2]!=(3,13):
            parser.error("这套固定版本使用 CPython 3.13 64 位")
        ensure_model(lab,args.model,offline=args.offline)
        home=lab/"venv"
        if home.exists() and not (home/"pyvenv.cfg").is_file():
            raise FileExistsError("已有 venv 目录不属于虚拟环境，保留不动")
        if not home.exists():
            venv.EnvBuilder(with_pip=True).create(home)
        py=venv_python(lab)
        if not args.offline or args.wheels:
            cmd=[str(py),"-I","-m","pip","install","--only-binary=:all:","--disable-pip-version-check"]
            if args.wheels:
                cmd.extend(["--no-index","--find-links",str(args.wheels.resolve())])
            subprocess.run(cmd+["-r",str(ROOT/"requirements.txt")],check=True)
    check(lab,blender)
    if not args.check:
        configure(ROOT,lab,blender)
    print("Portrait Fit 环境检查通过")


if __name__=="__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit("准备失败，已保留现有文件。"+str(exc))

