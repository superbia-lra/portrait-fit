"""Local version store. All operations on a completed version are read-only."""
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import warnings
from uuid import uuid4


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, payload):
    """Atomically replace a private control file, never an existing model."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    # Nested Windows projects can already approach the legacy path limit.
    temp = path.with_name(".p" + uuid4().hex[:10])
    with temp.open("x", encoding="utf-8", newline="\n") as fp:
        json.dump(payload, fp, ensure_ascii=False, allow_nan=False, indent=2)
        fp.write("\n")
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(temp, path)


def digest(path):
    h = sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _inside(root, rel):
    root = Path(root).resolve()
    result = (root / rel).resolve()
    if result == root or not result.is_relative_to(root):
        raise ValueError("文件位置超出工程目录")
    return result


def initialize(root):
    root = Path(root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("新建工程需要一个新目录或空目录，已有内容保持不变")
    root.mkdir(parents=True, exist_ok=True)
    for name in ("versions", "checks", "inputs"):
        (root/name).mkdir()
    save(root/"project.json", dict(schema=1, project_id=uuid4().hex, created=now(),
                                   recommended=None, adopted=None, versions={}, history=[],
                                   locked_regions=[]))


def state(root):
    data = load(Path(root)/"project.json")
    if data.get("schema") != 1 or not data.get("project_id"):
        raise ValueError("项目清单不兼容")
    return data


@contextmanager
def _guard(path):
    """Short, nonblocking OS file lock, released even on process interruption."""
    with open(path, "a+b") as fp:
        if fp.tell() == 0:
            fp.write(b"0")
            fp.flush()
        fp.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield  # closing the file releases the advisory lock


def _version_id(name):
    if not isinstance(name, str) or not re.fullmatch(r"v[0-9]{3,8}", name):
        raise ValueError("版本号应为 v001 等明确编号")
    return name


def begin(root, parent=None):
    root = Path(root).resolve()
    project = state(root)
    if parent is not None:
        version(root, parent)
    versions = _inside(root, "versions")
    number = max((int(d.name[1:]) for d in versions.iterdir()
                  if re.fullmatch(r"v[0-9]{3,8}", d.name)), default=0) + 1
    folder = versions/f"v{number:03d}"
    folder.mkdir()
    save(folder/"run.json", dict(project_id=project["project_id"], version=folder.name,
                                  run_id=uuid4().hex, created=now(), parent=parent, status="running",
                                  stage="inspect", hashes={}, steps=[]))
    return folder


def _active(folder):
    run = load(folder/"run.json")
    if run["version"] != folder.name or run["status"] == "ready":
        raise ValueError("已完成的版本不能修改")
    return run


def checkpoint(folder, stage, paths=(), **metadata):
    run = _active(folder)
    if {"run_id","project_id","version","status","hashes","steps"} & set(metadata):
        raise ValueError("不能覆盖运行标识")
    for item in paths:
        path = _inside(folder, item)
        run["hashes"][path.relative_to(folder.resolve()).as_posix()] = digest(path)
    run["steps"].append(dict(at=now(), stage=stage))
    run.update(stage=stage, **metadata)
    save(folder/"run.json", run)
    return run


def _validate(project, folder, run):
    if folder.name != run["version"] or project["project_id"] != run["project_id"]:
        raise ValueError("本轮标识与工程不符")
    required = {"head.blend","observations.json","fit.npz","reopen.json"}
    if run.get("linkage_schema") is not None:
        if run.get("tissue_schema") is None or run["linkage_schema"] != "linkage-1":
            raise ValueError("表情记录与软组织版本不符")
        required.add("review/linkage.html")
    if run.get("tissue_schema") is not None:
        required.update(("solution.json","scene-data/scene.json","review/metrics.json"))
        if run.get("brow_archive"):
            required.add("scene-data/brows.npz")
        if run.get("method")!="manual":
            required.add("review/tissue.html")
    if not required <= set(run["hashes"]):
        raise ValueError("缺少本轮拟合、场景或重开证明")
    for name, expected in run["hashes"].items():
        path = _inside(folder, name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"{name} 已改变或丢失，保留原件，暂停依赖旧参数的操作")
    if run.get("tissue_schema") is not None:
        scene = load(folder/"scene-data"/"scene.json")
        solution = load(folder/"solution.json")
        if solution.get("linkage", {}).get("schema") != run.get("linkage_schema"):
            raise ValueError("表情记录与版本不符")
        archive = scene.get("geometry_sha256")
        if ((archive and archive!=run["hashes"].get("scene-data/geometry.npz"))
                or ("brows_sha256" in scene and
                    scene["brows_sha256"]!=run["hashes"].get("scene-data/brows.npz"))
                or solution.get("tissue",{}).get("schema")!=run["tissue_schema"]):
            raise ValueError("本轮场景重开验证未通过")
    proof = load(folder/"reopen.json")
    if proof.get("ok") is not True or proof.get("run_id") != run["run_id"]:
        raise ValueError("本轮场景重开验证未通过")


class DecisionLogWarning(UserWarning):
    pass


def _history(root, project, event):
    event = dict(at=now(), **event)
    project["history"].append(event)
    save(root/"project.json", project)
    # project.json is the authoritative transaction. A secondary text log
    # cannot turn an already committed adoption into a reported failure.
    try:
        path=_inside(root,"decisions.md")
        if path != root/"decisions.md":
            raise ValueError("日志路径异常")
        with path.open("a", encoding="utf8") as fp:
            fp.write(f"- {event['at']}  {event['action']}  {event['version']}\n")
    except (OSError, ValueError):
        warnings.warn("工程记录已保存，decisions.md 写入失败，请以 project.json 为准", DecisionLogWarning)


def finish(folder, *, recommend):
    folder = Path(folder).resolve()
    root = folder.parents[1]
    with _guard(root/".state.lock"):
        project = state(root)
        run = _active(folder)
        _validate(project, folder, run)
        if folder.name in project["versions"]:
            raise ValueError("已登记的版本不能替换")
        run.update(status="ready", stage="complete", finished=now())
        save(folder/"run.json", run)
        project["versions"][folder.name] = digest(folder/"run.json")
        if recommend:
            project["recommended"] = folder.name
        _history(root, project, dict(action="recommend" if recommend else "candidate", version=folder.name))


def version(root, name=None):
    root = Path(root).resolve()
    project = state(root)
    if name is None:
        name = project["adopted"] or project["recommended"]
    if not name:
        raise ValueError("尚无已核验的版本，不会自动启动拟合")
    name = _version_id(name)
    folder = _inside(root, Path("versions")/name)
    expected = project["versions"].get(name)
    if not expected or digest(folder/"run.json") != expected:
        raise ValueError("该版本未登记或清单有改动")
    run = load(folder/"run.json")
    if run["status"] != "ready":
        raise ValueError("该版本尚未完成")
    _validate(project, folder, run)
    return folder


def select(root, name, *, action):
    root = Path(root).resolve()
    if action not in ("adopt", "rollback"):
        raise ValueError("采用或回退需要明确的操作")
    _version_id(name)
    with _guard(root/".state.lock"):
        version(root, name)
        project = state(root)
        project["adopted"] = name
        _history(root, project, dict(action=action, version=name))
    return name


def _source(r):
    return {key:r.get(key) for key in ("sha256","group","pixel_hash","dhash","dhash_mirror","crop_hash")}


def same_source(a,b):
    """Conservative first-use guard. A small hash distance never proves identity."""
    if any(a.get(k) and a[k] == b.get(k) for k in ("sha256","pixel_hash","crop_hash")):
        return True
    hashes = ("dhash", "dhash_mirror")
    return any((int(a[i],16) ^ int(b[j],16)).bit_count() <= 3
               for i in hashes for j in hashes if a.get(i) and b.get(j))


def _prior(root):
    versions = _inside(root, "versions")
    for path in sorted(versions.glob("v*/observations.json")):
        for row in load(path):
            yield _source(row) | {"path":row.get("path")}
    for old in sorted(_inside(root, "checks").glob("c*/freeze.json")):
        ledger = load(old)
        info = old.with_name("observations.json")
        if not info.is_file() or digest(info) != ledger["observations"]:
            raise ValueError("既有检查的观察档丢失或变更，不能重置首次验证记录")
        for source,row in zip(ledger["sources"], load(info), strict=True):
            yield source | {"path":row.get("path")}


def group_id(row):
    return (row.get("group") or "unknown").strip().casefold() or "unknown"


def freeze(root, folders, rows, protocol):
    """Register a frozen comparison BEFORE any held-out scoring or display."""
    root = Path(root).resolve()
    project = state(root)
    checks = _inside(root, "checks")
    if not folders or not rows:
        raise ValueError("检查需要版本与参考照")
    used = {}
    for folder in folders:
        if version(root, folder.name) != folder.resolve():
            raise ValueError("检查版本与当前工程不符")
        used[folder.name] = project["versions"][folder.name]
    with _guard(checks/".ledger.lock"):
        prior = list(_prior(root))
        known = {group_id(r) for r in prior}
        sources = [_source(row) for row in rows]
        # A used image also consumes its current shooting group.
        reused = {group_id(r) for r in sources if any(same_source(r, p) for p in prior)}
        from .overlap import FrameCheck
        compare = FrameCheck(root).compare
        uncertain = set()
        for row in rows:
            group = group_id(row)
            if group in reused or group in known or group == "unknown" or "unknown" in known:
                continue
            for previous in prior:
                match = compare(row, previous)
                if match:
                    reused.add(group)
                    break
                if match is None:
                    uncertain.add(group)
        for i,r in enumerate(sources):
            group = group_id(r)
            if group in reused or (group != "unknown" and group in known):
                kind = "recheck"
            elif group == "unknown" or "unknown" in known or group in uncertain:
                kind = "unverified"
            else:
                kind = "fresh"
                for j in range(i):
                    if same_source(r, sources[j]) or compare(rows[i], rows[j]) is True:
                        kind = "recheck"
                        break
            r["kind"] = kind
        folder = checks/("c"+uuid4().hex[:12])
        folder.mkdir()
        save(folder/"observations.json", rows)
        save(folder/"freeze.json", dict(check_id=folder.name, at=now(), project_id=project["project_id"],
             versions=used, recommended=project["recommended"], adopted=project["adopted"],
             sources=sources, protocol=protocol, observations=digest(folder/"observations.json")))
    return folder


def resume_check(root, check_id, protocol):
    if not re.fullmatch(r"c[0-9a-f]{12}", check_id):
        raise ValueError("检查编号无效")
    root = Path(root).resolve()
    folder = _inside(root, Path("checks")/check_id)
    snap = load(folder/"freeze.json")
    project = state(root)
    if (snap["protocol"] != protocol or snap["project_id"] != project["project_id"]
            or snap["check_id"] != check_id or (folder/"result.json").exists()
            or digest(folder/"observations.json") != snap["observations"]):
        raise ValueError("只能续做同一项未完成的冻结检查")
    for name, expected in snap["versions"].items():
        if digest(version(root, name)/"run.json") != expected:
            raise ValueError("冻结的检查版本已变化")
    return folder

