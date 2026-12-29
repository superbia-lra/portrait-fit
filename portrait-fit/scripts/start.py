"""Small Windows folder picker and drag-and-drop launcher. Creates new projects only."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]


class LauncherParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("请选择明确的照片文件或目录")


def _path(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("不能使用空路径")
    return Path(value)


def pick():
    from tkinter import Tk, filedialog
    app=Tk()
    app.withdraw()
    try:
        return filedialog.askdirectory(title="请选择同一个人的照片文件夹",mustexist=True)
    finally:
        app.destroy()


def exterior(lab, project, version):
    """Only ever open a page made in this new session's sibling folder."""
    target=project.with_name(project.name+"-look")
    if target.exists() or target.is_symlink():
        print("外观目录已存在，保留原有文件。")
        return None
    cmd=[sys.executable,"-B",str(ROOT/"scripts"/"portrait.py"),"look","--light-study","--lab",str(lab),
         "--project",str(project),"--version",version.name,"--out",str(target)]
    print("正在生成皮肤、眉睫与发型。会保留原来的中性工程。",flush=True)
    try:
        child=subprocess.run(cmd,capture_output=True,encoding="utf8",errors="replace")
        reply=json.loads(child.stdout)
        if child.returncode or not isinstance(reply,dict) or not reply.get("ok"):
            print("外观未导出。",reply.get("message","请检查环境。") if isinstance(reply,dict) else "")
            return None
        page=target/"index.html"
        blend=target/"look.blend"
        for item in (page,blend,target/"verified.json"):
            if item.resolve()!=item or item.is_symlink() or not item.is_file() or not item.stat().st_size:
                raise ValueError("外观文件未完成")
        print("彩色工程",blend)
        print("原照与外观",page)
        trial=target/"lighting"/"light.blend"
        if reply.get("light_model") and trial.is_file() and trial.resolve()==trial:
            print("试光副本",trial)
        if reply.get("segmented") and reply.get("light_notice"):
            print(reply["light_notice"])
        if not reply.get("segmented"):
            print("未加载分割模型，本次按颜色估计头发。")
        return page
    except (OSError,ValueError,RuntimeError):
        print("外观未能通过检查，已保留可编辑的中性头模。")
        return None


def run(argv=None):
    parser=LauncherParser(description="选择照片文件夹，自动新建一个独立的 Blender 头模工程",allow_abbrev=False)
    parser.add_argument("photos",nargs="*",type=_path)
    parser.add_argument("--lab",type=_path)
    parser.add_argument("--appearance",action="store_true",help="一并生成独立的外观对照")
    parser.add_argument("--geometry-only",action="store_true",help="跳过外观，只建原始头模")
    parser.add_argument("--no-open",action="store_true",help="完成后只打印文件位置")
    args=parser.parse_args(argv)
    paths=args.photos
    if not paths:
        folder=pick()
        if not folder:
            return 0
        paths=[Path(folder)]
    cfg=ROOT/"runtime.json"
    local=json.loads(cfg.read_text(encoding="utf-8-sig")) if cfg.is_file() else {}
    if not isinstance(local,dict) or any(k in local and
            (not isinstance(local[k],str) or not local[k].strip()) for k in ("lab","blender")):
        print("runtime.json 本机路径配置有误，请检查后重试。")
        return 1
    lab=Path(args.lab or os.getenv("PORTRAIT_FIT_LAB") or local.get("lab") or
             ROOT.parents[1]/"PortraitFit-Lab").resolve()
    name=datetime.now().strftime("%Y%m%d-%H%M%S-")+uuid4().hex[:5]
    project=lab/"portraits"/name
    cmd=[sys.executable,"-B",str(ROOT/"scripts"/"portrait.py"),"new","--small-faces","--lab",str(lab),
         "--project",str(project),"--photos",*(str(p.resolve()) for p in paths)]
    print("正在本机读取照片、拟合中性头模，并用独立 Blender 进程复核。")
    print("本次工程将保存在",project,flush=True)
    task=subprocess.run(cmd,capture_output=True,encoding="utf8",errors="replace")
    try:
        reply=json.loads(task.stdout)
    except ValueError:
        print("程序未正常返回。请先运行 portrait.py doctor 检查环境。")
        return 1
    if not isinstance(reply,dict):
        print("程序没有返回可核实的状态。")
        return 1
    if task.returncode or not reply.get("ok"):
        print(reply.get("message","未产生可用工程"))
        for item in reply.get("skipped",[]):
            print(item.get("id",""), item.get("reason",""))
        return 1
    info=json.loads((project/"project.json").read_text(encoding="utf8"))
    version=project/"versions"/info["recommended"]
    head=version/"head.blend"
    report=version/"review"/"index.html"
    if not head.is_file() or not report.is_file():
        print("工程缺少文件，请保留目录用于续做。")
        return 1
    print("头模",head)
    print("对照",report)
    # Use the newly created version's own page. Never open a path from stdout.
    linked = report.with_name("linkage.html")
    try:
        if (linked.is_relative_to(project / "versions") and not linked.is_symlink()
                and linked.resolve() == linked and linked.is_file() and linked.stat().st_size):
            print("表情联动", linked)
    except (OSError, RuntimeError):
        pass  # An unavailable optional page must not prevent opening the main review.
    if (version/"review"/"likeness.html").is_file():
        print("神韵",version/"review"/"likeness.html")
    if (version/"review"/"tissue.html").is_file():
        print("软组织",version/"review"/"tissue.html")
    if reply.get("window_views"):
        print("有",reply["window_views"],"张远景通过局部检测找回，请在对照页核对人物。")
    if reply.get("warning"):
        print(reply["warning"])
    if reply.get("depth_insufficient"):
        print("部分角度缺乏实拍支持，详见对照页。")
    if reply.get("skipped_count"):
        print("有",reply["skipped_count"],"张照片未计入，请查看对照页。")
    if args.appearance and not args.geometry_only:
        report=exterior(lab,project,version) or report
    if not args.no_open and os.name=="nt":
        try:
            os.startfile(str(report))
        except OSError:
            print("请用浏览器打开上方对照页。")
    return 0


def main(argv=None):
    try:
        return run(argv)
    except (OSError,ValueError,KeyError,ImportError,TypeError,RuntimeError):
        print("启动失败。请核对照片路径和 runtime.json 配置，或运行 portrait.py doctor。")
        return 1


if __name__=="__main__":
    sys.exit(main())

