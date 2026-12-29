"""Portable archive and non-destructive user installation."""
from pathlib import Path
import hashlib
import io
import json
import os
import shutil
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import package_skill as pkg


APPEARANCE_FILES = {
    "assets/look.html", "references/appearance.md",
    *("scripts/portrait_fit/"+k+".py" for k in (
        "look","look_beard","look_whiskers","look_input","look_light","look_marks","look_model","look_review","look_sample","look_shader",
        "look_skin","look_strands","blender_look","blender_fibers")),
}

EXPRESSION_FILES = {
    "assets/face_units_v1.npz", "assets/face_units_v1.json", "assets/CC0-FaceUnits.txt",
    "assets/linkage.html", "references/expression.md",
    "scripts/portrait_fit/linkage.py", "scripts/portrait_fit/link_basis.py",
    "scripts/portrait_fit/link_prior.py", "scripts/portrait_fit/link_solver.py",
    "scripts/portrait_fit/link_guard.py", "scripts/portrait_fit/link_review.py",
    "scripts/portrait_fit/link_score.py",
    "scripts/portrait_fit/link_calibration.py",
    "scripts/portrait_fit/link_curve.py",
    "scripts/portrait_fit/link_skin.py",
    "scripts/portrait_fit/link_aperture.py",
    "scripts/portrait_fit/link_map.py", "scripts/portrait_fit/link_readout.py",
}


def staged(tmp_path):
    source = tmp_path / "portrait-fit"
    for name in pkg.FILES:
        dest = source / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "portrait-fit" / name, dest)
    return source


def test_deterministic_archive_has_only_runtime_code_docs_and_generic_asset(tmp_path):
    source = staged(tmp_path)
    original = pkg.archive(source)
    for item in ["runtime.json", "scripts/private.py", "scripts/portrait_fit/private.py",
                 "assets/private.html", "assets/selfie-multiclass-v1.tflite", "look.blend", "appearance.json", "references/portrait.md",
                 "assets/me.jpg", "head.blend", "assets/face_landmarker.task",
                 "assets/model.safetensors", "assets/sample.npz", "assets/delivery.npz",
                 "assets/photo-check.json", "assets/photo-local.json", "assets/evidence.json"]:
        (source / item).write_bytes(b"EXCLUDED local information")
    data = pkg.archive(source)
    assert data == original
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert z.testzip() is None
        files = z.namelist()
        assert len(files) == len(set(files)) == len(pkg.FILES)
        assert set(files) == {"portrait-fit/" + name for name in pkg.FILES}
        assert all(f.startswith("portrait-fit/") and ".." not in f for f in files)
        assert all(b"EXCLUDED" not in z.read(f) for f in files)
        for name in ["SKILL.md", "开始建模.cmd", "scripts/portrait.py", "scripts/start.py",
                     "scripts/prepare_runtime.py", "assets/head_v1.npz", "assets/review.html", "assets/pair.html",
                     "assets/tissue.html", "references/commands.md", "references/tissue.md",
                     "agents/openai.yaml", "requirements.txt", *EXPRESSION_FILES, *APPEARANCE_FILES]:
            assert z.read("portrait-fit/" + name) == (source / name).read_bytes()
        for module in (ROOT / "portrait-fit/scripts/portrait_fit").rglob("*.py"):
            assert module.relative_to(ROOT).as_posix() in files


def test_reject_missing_required_file_before_any_install(tmp_path):
    source = tmp_path / "portrait-fit"
    source.mkdir()
    with pytest.raises(FileNotFoundError):
        pkg.archive(source)


def test_publish_never_overwrites_unrelated_files(tmp_path):
    dest = tmp_path / "dist" / "portrait-fit.zip"
    pkg.publish(dest, b"A")
    pkg.publish(dest, b"A")
    with pytest.raises(FileExistsError):
        pkg.publish(dest, b"B")
    assert dest.read_bytes() == b"A"


def test_install_links_only_validated_machine_paths_and_refuses_existing_target(tmp_path):
    source = staged(tmp_path)
    target = tmp_path / "技能" / "portrait-fit"
    lab = tmp_path / "本机环境"
    lab.mkdir()
    exe = tmp_path / "blender.exe"
    exe.write_bytes(b"fake")
    config = source / "runtime.json"
    config.write_text(json.dumps({"lab":str(lab),"blender":str(exe),"extra":"private"}))
    with pytest.raises(ValueError):
        pkg.install(source, target)
    assert not target.exists()
    config.write_text(json.dumps({"lab":str(lab),"blender":str(exe)}))
    pkg.install(source, target)
    assert json.loads((target / "runtime.json").read_text(encoding="utf8")) == json.loads(config.read_text())
    assert pkg.archive(target) == pkg.archive(source)
    (target / "SKILL.md").write_text("local edit")
    with pytest.raises(FileExistsError):
        pkg.install(source, target)
    assert (target / "SKILL.md").read_text() == "local edit"


@pytest.fixture
def short_home():
    # Simulate the short .codex path even if pytest's nested Windows sandbox
    # directory would take the full backup tree beyond MAX_PATH.
    import tempfile
    with tempfile.TemporaryDirectory(prefix="pf4-") as folder:
        yield Path(folder).resolve()


def installed(tmp_path):
    src=staged(tmp_path)
    host=tmp_path/"local"
    target=host/"skills"/"portrait-fit"
    exe=tmp_path/"blender.exe"
    exe.write_bytes(b"fake")
    (src/"runtime.json").write_text(json.dumps(dict(lab=str(tmp_path),blender=str(exe))))
    (src/"SKILL.md").write_text("baseline")
    pkg.install(src,target)
    original=pkg.archive(src)
    (src/"SKILL.md").write_text("upgrade")
    return src,host,target,original


@pytest.mark.parametrize("kind",["local","extra","unexpected_path"])
def test_upgrade_rejects_unknown_local_changes(tmp_path,kind):
    src,host,target,old=installed(tmp_path)
    if kind=="local":
        (target/"SKILL.md").write_text("local")
    elif kind=="extra":
        (target/"personal.txt").write_text("do not lose this")
    else:
        target=target.parent/".."/"skills"/"portrait-fit"
    with pytest.raises(ValueError):
        pkg.upgrade(src,target,old)
    assert (target/"SKILL.md").read_text()==("local" if kind=="local" else "baseline")
    assert not (host/"portrait-fit-backups").exists()


def test_upgrade_preserves_a_complete_backup_and_exact_configuration(short_home):
    src,host,target,old=installed(short_home)
    runtime=target/"runtime.json"
    raw=runtime.read_bytes()+b"\n"
    runtime.write_bytes(raw)
    backup=pkg.upgrade(src,target,old)
    assert backup.parent.parent == host/"portrait-fit-backups"
    assert pkg.archive(backup)==old
    assert pkg.archive(target)==pkg.archive(src)
    assert runtime.read_bytes()==(backup/"runtime.json").read_bytes()==raw
    assert pkg.upgrade(src,target,old)==backup
    assert not (host/"skills"/"other").exists()
    pkg.restore(src,target,old)
    assert pkg.archive(target)==old
    assert runtime.read_bytes()==raw


def test_upgrade_failure_restores_existing_directory(short_home,monkeypatch):
    src,host,target,old=installed(short_home)
    rename=Path.rename
    def fail(path,dest):
        if path.name=="pending" and dest==target:
            raise OSError("locked")
        return rename(path,dest)
    monkeypatch.setattr(Path,"rename",fail)
    with pytest.raises(OSError,match="locked"):
        pkg.upgrade(src,target,old)
    assert pkg.archive(target)==old


@pytest.fixture
def pair(short_home, monkeypatch):
    # Keep failure-injection tests independent of the evolving release manifest.
    monkeypatch.setattr(pkg, "FILES", ("SKILL.md", "scripts/portrait.py"))
    return installed(short_home)


@pytest.mark.parametrize("historical", [False, True], ids=["synthetic", "historical"])
def test_cli_roundtrip_published_releases_stay_intact(short_home, monkeypatch, historical):
    """Only the original archives are read. All commands run against a fake home/repo."""
    assert pkg.PREVIOUS == "portrait-fit-v0.3.zip"
    assert pkg.RELEASE == "portrait-fit-v0.5.zip"
    assert pkg.BASELINE == "96894891c0b95af96e8160bb4eec9cce02e8768b90eed9fad47d0b0de02321ac"
    if not historical:
        monkeypatch.setattr(pkg, "FILES", ("SKILL.md", "scripts/portrait.py", "assets/linkage.html"))
    source = staged(short_home)
    host = short_home / ".codex"
    target = host / "skills" / "portrait-fit"
    older = {}
    if historical:
        # dist/ is excluded from git. Clean checkouts run the synthetic trial.
        if not (ROOT / "dist" / pkg.PREVIOUS).exists():
            pytest.skip("本地未存放 0.3 历史包")
        baseline = pkg._previous()
        for name, digest in (
            ("portrait-fit.zip", "0d4ffd843452fa8d4e0d440b508d65c7af88e6c02fc82b938916f3d684e937d0"),
            ("portrait-fit-v0.2.zip", "164ae999824073d3ee5799d028c0ffb98e129cac23e1f06388a7d335126240c8"),
        ):
            path = ROOT / "dist" / name
            if path.is_file():
                older[name] = path.read_bytes()
                assert hashlib.sha256(older[name]).hexdigest() == digest
    else:
        # Exercise both removal of an old member and addition of a new one.
        (source / "scripts/legacy.py").write_bytes(b"old")
        with monkeypatch.context() as patch:
            patch.setattr(pkg, "FILES", ("SKILL.md",))
            older["portrait-fit-v0.2.zip"] = pkg.archive(source)
            patch.setattr(pkg, "FILES", ("SKILL.md", "scripts/legacy.py"))
            baseline = pkg.archive(source)
        monkeypatch.setattr(pkg, "BASELINE", hashlib.sha256(baseline).hexdigest())
    dist = short_home / "dist"
    dist.mkdir()
    exe = short_home / "blender.exe"
    exe.write_bytes(b"fake")
    raw = b"\xef\xbb\xbf" + json.dumps(dict(lab=str(short_home), blender=str(exe))).encode() + b"\r\n"
    for name, blob in older.items():
        (dist / name).write_bytes(blob)
        pkg._materialize(blob, pkg._location(target, blob), raw)
    (dist / pkg.PREVIOUS).write_bytes(baseline)
    backup = pkg._location(target, baseline)
    pkg._materialize(baseline, target, raw)
    monkeypatch.setattr(pkg, "REPO", short_home)
    monkeypatch.setattr(pkg, "SOURCE", source)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: short_home))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["package_skill.py", *args])
        pkg.main()

    run()
    release = (dist / pkg.RELEASE).read_bytes()
    if historical:
        with zipfile.ZipFile(io.BytesIO(baseline)) as old, zipfile.ZipFile(io.BytesIO(release)) as new:
            assert set(pkg._members(new)) == set(pkg._members(old)) | EXPRESSION_FILES | APPEARANCE_FILES
    checksum = hashlib.sha256(release).hexdigest() + "  portrait-fit-v0.5.zip\n"
    digest_file = dist / "portrait-fit-v0.5.zip.sha256"
    assert digest_file.read_bytes() == checksum.encode("ascii")
    assert not (source / "runtime.json").exists()
    digest_file.write_bytes(b"bad checksum")
    with pytest.raises(ValueError, match=r"0\.5 存档校验失败"):
        run("--upgrade")
    assert pkg._matches(target, baseline, raw) and not backup.exists()
    digest_file.write_bytes(checksum.encode("ascii"))
    run("--upgrade")
    assert pkg._matches(target, release, raw)
    assert not (target / "scripts/legacy.py").exists()
    assert (target / "assets/linkage.html").is_file()
    assert pkg._matches(backup, baseline, raw)
    backup_id = backup.stat().st_ino
    # A later source edit cannot prevent restoring the published version.
    original = (source / "SKILL.md").read_bytes()
    (source / "SKILL.md").write_text("development")
    run("--restore")
    assert pkg._matches(target, baseline, raw)
    assert not (target / "assets/linkage.html").exists()
    if not historical:
        assert (target / "scripts/legacy.py").read_bytes() == b"old"
    assert pkg._matches(backup.with_name("v0.5"), release, raw)
    run("--restore")
    with pytest.raises(ValueError):
        run("--upgrade")
    (source / "SKILL.md").write_bytes(original)
    run("--upgrade")
    assert pkg._matches(target, release, raw)
    assert backup.stat().st_ino == backup_id
    assert pkg._matches(backup, baseline, raw)
    assert (dist / pkg.PREVIOUS).read_bytes() == baseline
    for name, blob in older.items():
        assert (dist / name).read_bytes() == blob
        assert pkg._matches(pkg._location(target, blob), blob, raw)
    (dist / pkg.RELEASE).write_bytes(b"tampered")
    with pytest.raises(ValueError, match=r"0\.5 存档校验失败"):
        run("--restore")
    (dist / pkg.RELEASE).write_bytes(release)
    (dist / pkg.PREVIOUS).write_bytes(b"tampered")
    with pytest.raises(ValueError, match=r"0\.3"):
        run("--upgrade")
    assert pkg._matches(target, release, raw)


def test_upgrade_uses_valid_installed_runtime_only(pair):
    source, _, target, old = pair
    config = target / "runtime.json"
    raw = config.read_bytes()
    (source / "runtime.json").write_text('{"lab":"other"}')
    config.write_text('{"lab":"invalid","blender":"missing"}')
    with pytest.raises(ValueError):
        pkg.upgrade(source, target, old)
    assert not pkg._location(target, old).exists()
    config.write_bytes(raw)
    backup = pkg.upgrade(source, target, old)
    assert config.read_bytes() == (backup / "runtime.json").read_bytes() == raw
    config.write_bytes(raw + b"\n")
    for command in (pkg.upgrade, pkg.restore):
        with pytest.raises(ValueError):
            command(source, target, old)
    assert config.read_bytes() == raw + b"\n"


@pytest.mark.parametrize("conflict", ["backup", "pending", f"v{pkg.VERSION}"])
def test_upgrade_never_overwrites_a_conflicting_directory(pair, conflict):
    source, _, target, old = pair
    backup = pkg._location(target, old)
    folder = backup if conflict == "backup" else backup.with_name(conflict)
    folder.mkdir(parents=True)
    (folder / "keep.txt").write_bytes(b"untouched")
    with pytest.raises((FileExistsError, ValueError)):
        pkg.upgrade(source, target, old)
    assert (folder / "keep.txt").read_bytes() == b"untouched"
    assert pkg._unmodified(target, old)


@pytest.mark.parametrize("area", ["target", "backup", "saved"])
def test_refuse_modified_versions_in_either_direction(pair, area):
    source, _, target, old = pair
    backup = pkg.upgrade(source, target, old)
    folder = target if area == "target" else backup
    if area == "saved":
        pkg.restore(source, target, old)
        folder = backup.with_name(f"v{pkg.VERSION}")
    (folder / "SKILL.md").write_text("local edits")
    for command in (pkg.upgrade, pkg.restore):
        with pytest.raises((FileExistsError, ValueError)):
            command(source, target, old)
    assert (folder / "SKILL.md").read_text() == "local edits"


@pytest.mark.parametrize("part", ["target", "source", "pending", "backup_parent"])
def test_reject_directory_redirections_without_writing_outside(pair, part, monkeypatch):
    source, host, target, old = pair
    backup = pkg._location(target, old)
    link = {"target": target / "scripts", "source": source / "scripts",
            "pending": backup.with_name("pending"), "backup_parent": backup.parent}[part]
    outside = host / "outside"
    if link.exists():
        link.rename(outside)
    else:
        outside.mkdir()
        link.parent.mkdir(parents=True, exist_ok=True)
    before = {p.name: p.read_bytes() for p in outside.iterdir()}
    if os.name == "nt":
        # Real junctions do not require Developer Mode. Some restricted Windows
        # sandboxes disallow all reparse points, so simulate resolution there.
        import _winapi
        try:
            _winapi.CreateJunction(str(outside), str(link))
        except PermissionError:
            shutil.copytree(outside, link, dirs_exist_ok=True)
            resolve = Path.resolve

            def redirected(path, *args, **kwargs):
                if path.is_relative_to(link):
                    return outside / path.relative_to(link)
                return resolve(path, *args, **kwargs)

            monkeypatch.setattr(Path, "resolve", redirected)
    else:
        link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        pkg.upgrade(source, target, old)
    assert {p.name: p.read_bytes() for p in outside.iterdir()} == before
    assert (target / "SKILL.md").read_text() == "baseline"


@pytest.mark.parametrize("phase", ["upgrade", "restore", "repeat_upgrade", "unknown"])
def test_resume_only_verified_interrupted_renames(pair, phase):
    source, _, target, old = pair
    new = pkg.archive(source)
    raw = (target / "runtime.json").read_bytes()
    backup = pkg._location(target, old)
    pending = backup.with_name("pending")
    saved = backup.with_name(f"v{pkg.VERSION}")
    if phase in ("upgrade", "unknown"):
        pkg._materialize(new, pending, raw)
        target.rename(backup)
    else:
        pkg.upgrade(source, target, old)
        pkg._materialize(old, pending, raw)
        target.rename(saved)
    if phase == "unknown":
        (pending / "runtime.json").write_bytes(raw + b"\n")
        with pytest.raises(ValueError):
            pkg.upgrade(source, target, old)
        assert not target.exists() and pending.exists()
    elif phase == "restore":
        pkg.restore(source, target, old)
        assert pkg._matches(target, old, raw)
    else:
        pkg.upgrade(source, target, old)
        assert pkg._matches(target, new, raw)
    assert pkg._matches(backup, old, raw)


def test_restore_failure_keeps_old_backup_and_allows_retry(pair, monkeypatch):
    source, _, target, old = pair
    new = pkg.archive(source)
    backup = pkg.upgrade(source, target, old)
    rename = Path.rename

    def fail(path, dest):
        if path.name == "pending" and dest == target:
            raise OSError("locked")
        return rename(path, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail)
        with pytest.raises(OSError, match="locked"):
            pkg.restore(source, target, old)
    assert pkg._unmodified(target, new) and pkg._unmodified(backup, old)
    pkg.restore(source, target, old)
    assert pkg._unmodified(target, old) and pkg._unmodified(backup, old)


def test_partial_staging_write_is_retryable(pair, monkeypatch):
    source, _, target, old = pair
    backup = pkg._location(target, old)
    publish = pkg.publish

    def failed_write(path, data):
        if path.name == "portrait.py":
            raise OSError("disk full")
        publish(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(pkg, "publish", failed_write)
        with pytest.raises(OSError, match="disk full"):
            pkg.upgrade(source, target, old)
    assert pkg._unmodified(target, old)
    assert not list(backup.parent.iterdir())
    pkg.upgrade(source, target, old)
    assert pkg._unmodified(backup, old)


@pytest.mark.parametrize("restoring", [False, True])
def test_rollback_on_failed_post_swap_check(pair, monkeypatch, restoring):
    source, _, target, old = pair
    new = pkg.archive(source)
    raw = (target / "runtime.json").read_bytes()
    if restoring:
        pkg.upgrade(source, target, old)
    before, after = (new, old) if restoring else (old, new)
    matches = pkg._matches

    def fail_post_check(folder, blob, config):
        if folder == target and blob == after:
            raise OSError("cannot verify")
        return matches(folder, blob, config)

    command = pkg.restore if restoring else pkg.upgrade
    with monkeypatch.context() as patch:
        patch.setattr(pkg, "_matches", fail_post_check)
        with pytest.raises(OSError, match="cannot verify"):
            command(source, target, old)
    assert pkg._matches(target, before, raw)
    command(source, target, old)
    assert pkg._matches(target, after, raw)
    assert pkg._matches(pkg._location(target, old), old, raw)


@pytest.mark.parametrize("member", [
    "portrait-fit/../keep.txt", "portrait-fit/..\\keep.txt", "portrait-fit/C:/keep.txt",
    "portrait-fit/runtime.json", "outside/file.py", "portrait-fit/symlink",
])
def test_reject_unsafe_archive_before_staging(tmp_path, member):
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w") as z:
        item = zipfile.ZipInfo(member)
        if member.endswith("symlink"):
            item.external_attr = 0o120777 << 16
        z.writestr(item, b"content")
    with pytest.raises(ValueError):
        pkg._materialize(blob.getvalue(), tmp_path / "stage", b"{}")
    assert not list(tmp_path.iterdir())


def test_install_point_release_preserves_0_3_and_0_4_generations(short_home, monkeypatch):
    source = staged(short_home)
    host = short_home / ".codex"
    target = host / "skills" / "portrait-fit"
    dist = short_home / "dist"
    dist.mkdir()
    for version in ("0.3", "0.4"):
        path = ROOT / "dist" / f"portrait-fit-v{version}.zip"
        if not path.exists():
            pytest.skip("No local historical release")
        shutil.copyfile(path, dist / path.name)
    old, base = [(dist / name).read_bytes() for name in (pkg.PREVIOUS, "portrait-fit-v0.4.zip")]
    exe = short_home / "blender.exe"
    exe.write_bytes(b"fake")
    raw = json.dumps(dict(lab=str(short_home), blender=str(exe))).encode()
    pkg._materialize(old, target, raw)
    first = pkg._switch(target, old, base, restoring=False)
    monkeypatch.setattr(pkg, "REPO", short_home)
    monkeypatch.setattr(pkg, "SOURCE", source)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: short_home))

    def call(action, version):
        monkeypatch.setattr(sys, "argv", ["package_skill.py", action, "--base-version", version])
        pkg.main()

    second = pkg._location(target, base)
    package = pkg.archive(source)
    assert package != base
    call("--upgrade", "0.4")
    assert pkg._matches(first, old, raw) and pkg._matches(second, base, raw)
    assert pkg._matches(target, package, raw)
    call("--restore", "0.4")
    assert pkg._matches(target, base, raw)
    call("--upgrade", "0.4")
    assert pkg._matches(target, package, raw)
    (dist / "portrait-fit-v0.4.zip").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="0.4"):
        call("--restore", "0.4")
    assert pkg._matches(target, package, raw)
    call("--restore", "0.3")
    assert pkg._matches(target, old, raw)
    assert pkg._matches(first, old, raw) and pkg._matches(second, base, raw)
    call("--upgrade", "0.3")
    assert pkg._matches(target, package, raw)


def test_cli_upgrades_last_patch_with_profile_and_rolls_back(short_home,monkeypatch):
    baseline="0.4.1"
    name="portrait-fit-v"+baseline+".zip"
    if not (ROOT/"dist"/name).is_file():
        pytest.skip("No local historical release")
    (short_home/"dist").mkdir()
    shutil.copyfile(ROOT/"dist"/name,short_home/"dist"/name)
    source=staged(short_home)
    monkeypatch.setattr(pkg,"REPO",short_home)
    monkeypatch.setattr(pkg,"SOURCE",source)
    monkeypatch.setattr(Path,"home",classmethod(lambda cls:short_home))
    old=pkg._previous(baseline)
    target=short_home/".codex"/"skills"/"portrait-fit"
    exe=short_home/"blender.exe"
    exe.write_bytes(b"stub")
    config=json.dumps(dict(lab=str(short_home),blender=str(exe)),indent=2).encode()
    pkg._materialize(old,target,config)
    def call(*args):
        monkeypatch.setattr(sys,"argv",["package_skill.py",*args])
        pkg.main()
    call()
    latest=(short_home/"dist"/pkg.RELEASE).read_bytes()
    assert latest==pkg.archive(source)
    call("--upgrade","--base-version",baseline)
    backup=pkg._location(target,old)
    assert pkg._matches(target,latest,config)
    assert pkg._matches(backup,old,config)
    assert all((target/name).is_file() for name in APPEARANCE_FILES)
    call("--restore","--base-version",baseline)
    assert pkg._matches(target,old,config)
    assert pkg._matches(backup,old,config)
    assert not (target/"assets/look.html").exists()
    call("--upgrade","--base-version",baseline)
    assert pkg._matches(target,latest,config)


