"""Produce a reproducible portable Skill. Never enumerate user data for distribution."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import stat
import tempfile
import zipfile

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "portrait-fit"
BASELINE = "96894891c0b95af96e8160bb4eec9cce02e8768b90eed9fad47d0b0de02321ac"
PREVIOUS_VERSION = "0.3"
INITIAL_04 = "9afa6d96dfc575812ef5800d6cb88c834a5a9fa2dae9b7efa60fb38d71b8d8e3"
INITIAL_041 = "db866034f63258fbcbf937a5ee0858ee821ea7153cc16c0fd6c11f91af8b3ec7"
VERSION = "0.5"
PREVIOUS = f"portrait-fit-v{PREVIOUS_VERSION}.zip"
RELEASE = f"portrait-fit-v{VERSION}.zip"
MODULES = """
__init__ accents appearance arch blender_camera blender_edits blender_scene blender_studio
camera cli detail detail_guard evidence fit gaze head image_io jaw likeness manual mimic
linkage link_basis link_prior link_solver link_guard link_review link_score link_calibration link_curve link_skin link_aperture link_map link_readout
look look_beard look_whiskers look_input look_light look_marks look_model look_review look_sample look_shader look_skin look_strands blender_look blender_fibers
motion numerical observe overlap pair raster recovery review scene soft store strategy surface
lip_seam tissue_basis tissue_fit tissue_guard tissue_review tissue_sources workflow
traits/__init__ traits/report traits/lip traits/preview
""".split()
FILES = (
    "SKILL.md", "agents/openai.yaml", "开始建模.cmd", "requirements.txt",
    "assets/ORIGIN.md", "assets/head_v1.npz", "assets/review.html", "assets/pair.html",
    "assets/likeness.html", "assets/tissue.html", "assets/linkage.html",
    "assets/face_units_v1.npz", "assets/face_units_v1.json", "assets/CC0-FaceUnits.txt",
    "references/progress.md", "references/commands.md", "references/editing.md", "references/photos.md",
    "references/likeness.md", "references/tissue.md", "references/traits.md",
    "references/expression.md", "references/appearance.md", "assets/look.html",
    "scripts/portrait.py", "scripts/prepare_runtime.py", "scripts/start.py",
    *("scripts/portrait_fit/" + name + ".py" for name in MODULES)
)


def _plain(path):
    if path.is_symlink() or path.is_junction() or path.resolve() != path.absolute():
        raise ValueError(f"拒绝重定向路径 {path}")
    return path


def archive(source):
    root = _plain(source).resolve(strict=True)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name in sorted(FILES):
            path = root / name
            if path.resolve(strict=True) != path or not path.is_file():
                raise ValueError("意外的重定向或文件类型 " + name)
            member = zipfile.ZipInfo("portrait-fit/" + name, (2026, 12, 28, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            z.writestr(member, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return stream.getvalue()


def publish(path, data):
    _plain(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_file() and path.read_bytes() == data:
        return
    with path.open("xb") as output:
        output.write(data)


def _runtime(folder):
    path = _plain(folder / "runtime.json")
    if not path.is_file():
        raise ValueError("缺少本机运行配置")
    raw = path.read_bytes()
    config = json.loads(raw.decode("utf-8-sig"))
    if (not isinstance(config, dict) or set(config) != {"lab", "blender"} or
            not all(isinstance(s, str) and Path(s).is_absolute() for s in config.values()) or
            not Path(config["lab"]).is_dir() or not Path(config["blender"]).is_file()):
        raise ValueError("本机环境配置无效，请运行 prepare_runtime.py")
    return raw


def _members(z):
    """An older release has its own file list. Never extract arbitrary paths."""
    members = {}
    seen = set()
    for item in z.infolist():
        name = item.filename.removeprefix("portrait-fit/")
        parts = name.split("/")
        if (name == item.filename or "\\" in name or ":" in name
                or any(p in ("", ".", "..") or p.endswith((" ", ".")) for p in parts)
                or stat.S_ISLNK(item.external_attr >> 16)
                or parts[0].casefold() == "runtime.json" or name.casefold() in seen):
            raise ValueError("压缩包内存在无效路径或重定向")
        seen.add(name.casefold())
        members[name] = item
    if not members:
        raise ValueError("空压缩包")
    return members


def _materialize(blob, target, config):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        members = _members(z)
        _plain(target).mkdir(parents=True, exist_ok=False)
        for name, item in members.items():
            publish(target / name, z.read(item))
    publish(target / "runtime.json", config)
    if not _matches(target, blob, config):
        raise OSError("安装后文件与源文件不同")


def install(source, target):
    _materialize(archive(source), target, _runtime(source))


def _stage(blob, pending, config):
    # A failed write must never look like an interrupted, complete exchange.
    _plain(pending).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pf-", dir=pending.parent) as scratch:
        ready = Path(scratch) / "new"
        _materialize(blob, ready, config)
        if _plain(pending).exists():
            raise FileExistsError(pending)
        ready.rename(pending)


def _unmodified(folder, blob):
    """Only replace a complete known release. Unknown files travel nowhere."""
    if not folder.is_dir() or folder.resolve() != folder.absolute():
        return False
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        expected = _members(z)
        parents = {p.as_posix() for name in expected for p in Path(name).parents}
        todo = [folder]
        while todo:
            for f in todo.pop().iterdir():
                if f.is_symlink() or f.is_junction() or f.resolve() != f.absolute():
                    return False
                key = f.relative_to(folder).as_posix()
                if f.is_dir() and key in parents:
                    todo.append(f)
                elif not f.is_file():
                    return False
                elif key != "runtime.json":
                    if key not in expected or z.read(expected.pop(key)) != f.read_bytes():
                        return False
    return not expected and (folder / "runtime.json").is_file()


def _matches(folder, blob, config):
    return _unmodified(folder, blob) and (folder / "runtime.json").read_bytes() == config


def _location(target, old):
    if (not target.is_absolute() or target.name != "portrait-fit"
            or target.parent.name != "skills"):
        raise ValueError("只更新指定技能目录中的 portrait-fit")
    _plain(target)
    tag = hashlib.sha256(old).hexdigest()[:16]
    return _plain(target.parent.parent / "portrait-fit-backups" / tag / "portrait-fit")


def _exchange(target, other, backup):
    host = target.parent.parent
    for p in (target, other, backup):
        if not p.is_relative_to(host):
            raise ValueError("不能移动指向其他位置的目录")
        _plain(p)
    if not other.is_dir() or backup.exists():
        raise FileExistsError(backup)
    target.rename(backup)
    try:
        other.rename(target)
    except BaseException:
        if not target.exists() and not target.is_symlink():
            backup.rename(target)
        raise


def _resume(target, backup, pending, saved, old, new, restoring):
    """Only two complete states can occur between the two directory renames."""
    if not _unmodified(backup, old):
        raise ValueError("缺少可核对的安装目录及备份")
    config = _runtime(backup)
    if saved.exists():
        if not (_matches(pending, old, config) and _matches(saved, new, config)):
            raise ValueError("中断的切换存在未知文件或配置差异，已保留")
        incoming = pending if restoring else saved
    elif _matches(pending, new, config):
        incoming = pending
    else:
        raise ValueError("中断的升级没有可核对的暂存目录，已保留")
    if _plain(target).exists():
        raise FileExistsError(target)
    _plain(incoming).rename(target)


def _switch(target, old, new, *, restoring):
    """The original backup is immutable after the first successful upgrade."""
    backup = _location(target, old)
    pending = _plain(backup.with_name("pending"))
    saved = _plain(backup.with_name(f"v{VERSION}"))
    if not target.exists():
        _resume(target, backup, pending, saved, old, new, restoring)
    config = _runtime(target)
    before, after = (new, old) if restoring else (old, new)
    if not backup.exists():
        if restoring or saved.exists() or not _unmodified(target, old):
            raise ValueError("缺少备份、安装副本含未知修改或版本不符，已保留")
        incoming, outgoing = pending, backup
    else:
        if not _matches(backup, old, config):
            raise ValueError("已有备份或配置与预期不同，已保留")
        if _unmodified(target, new):
            if saved.exists() or (pending.exists() and not _matches(pending, old, config)):
                raise FileExistsError("暂存目录与安装状态冲突，已保留")
            if not restoring:
                return backup
            incoming, outgoing = pending, saved
        elif _unmodified(target, old):
            if pending.exists() or not _matches(saved, new, config):
                raise FileExistsError("已有备份，无法确认曾经还原，已保留")
            if restoring:
                return backup
            incoming, outgoing = saved, pending
        else:
            raise ValueError("安装副本含未知修改或版本不符，已保留")

    if not incoming.exists():
        _stage(after, incoming, config)
    if not _matches(incoming, after, config):
        raise FileExistsError(incoming)
    if (not _matches(target, before, config)
            or (outgoing != backup and not _matches(backup, old, config))):
        raise ValueError("切换前复核失败")
    _exchange(target, incoming, outgoing)
    try:
        if not _matches(target, after, config):
            raise ValueError("切换后复核失败")
        if (not _matches(outgoing, before, config)
                or (outgoing != backup and not _matches(backup, old, config))):
            raise ValueError("切换后保留的版本与预期不同，未覆盖")
    except BaseException:
        if _matches(outgoing, before, config):
            _exchange(target, outgoing, incoming)
        raise
    return backup


def upgrade(source, target, old):
    return _switch(target, old, archive(source), restoring=False)


def restore(source, target, old):
    return _switch(target, old, archive(source), restoring=True)


def _previous(version=PREVIOUS_VERSION):
    if version == PREVIOUS_VERSION:
        name, digest = PREVIOUS, BASELINE
    elif version == "0.4":
        name, digest = "portrait-fit-v0.4.zip", INITIAL_04
    elif version == "0.4.1":
        name, digest = "portrait-fit-v0.4.1.zip", INITIAL_041
    else:
        raise ValueError("未知的旧版")
    old = _plain(REPO / "dist" / name).read_bytes()
    if hashlib.sha256(old).hexdigest() != digest:
        raise ValueError(f"{version} 存档校验失败")
    return old


def _checksum(data):
    return (hashlib.sha256(data).hexdigest() + "  " + RELEASE + "\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--install", action="store_true", help="仅在本机创建新的 Skill 目录")
    commands.add_argument("--upgrade", action="store_true",
                          help=f"备份本机指定旧版并升级至 {VERSION}")
    commands.add_argument("--restore", action="store_true",
                          help="核对两版内容并恢复指定旧版，保留备份")
    parser.add_argument("--base-version", choices=(PREVIOUS_VERSION, "0.4", "0.4.1"),
                        help="升级或恢复时的旧版编号，默认 0.3")
    args = parser.parse_args()
    if args.base_version and not (args.upgrade or args.restore):
        parser.error("--base-version 仅用于升级和恢复")
    if args.install:
        target = Path.home() / ".codex" / "skills" / "portrait-fit"
        install(SOURCE, target)
        print("已核对本机副本", target)
        return
    dest = REPO / "dist" / RELEASE
    checksum = dest.with_suffix(".zip.sha256")
    if args.upgrade or args.restore:
        previous = args.base_version or PREVIOUS_VERSION
        old = _previous(previous)
        target = Path.home() / ".codex" / "skills" / "portrait-fit"
        if _plain(dest).exists() or _plain(checksum).exists():
            data = _plain(dest).read_bytes()
            if _plain(checksum).read_bytes() != _checksum(data):
                raise ValueError(f"{VERSION} 存档校验失败")
            if args.upgrade and archive(SOURCE) != data:
                raise ValueError(f"源码与已发布的 {VERSION} 不同，已保留")
        else:
            data = archive(SOURCE)
        backup = _switch(target, old, data, restoring=args.restore)
        if args.upgrade:
            print(f"已更新至 {VERSION}，旧版位置", backup)
        else:
            print(f"已恢复 {previous}", target)
        return
    data = archive(SOURCE)
    publish(dest, data)
    publish(checksum, _checksum(data))
    print(dest, len(FILES), "files", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()

