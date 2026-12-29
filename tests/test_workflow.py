"""CLI boundaries with synthetic observations and disposable project records."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from portrait_fit import manual, observe, store, workflow


ENTRY = Path(__file__).resolve().parents[1] / "portrait-fit" / "scripts" / "portrait.py"
LAB = Path(sys.prefix).parent


def invoke(capsys, *args, ok=True):
    from portrait_fit import cli

    code = cli.main(list(map(str, args)))
    result = json.loads(capsys.readouterr().out)
    assert (code == 0) == ok, result
    assert result["ok"] is ok
    assert result["message"]
    return result


def forbidden(*args, **kwargs):
    pytest.fail("unexpected runtime access, detection or build")


@pytest.fixture
def project(tmp_path, monkeypatch):
    from portrait_fit import cli

    def probe(executable):
        if executable != Path(sys.executable):
            pytest.fail("unexpected Blender invocation")
        return "5.3.1", None

    monkeypatch.setattr(cli, "_probe_blender", probe)
    monkeypatch.setenv("PORTRAIT_FIT_LAB", str(LAB))
    monkeypatch.setenv("BLENDER_EXE", str(tmp_path / "missing blender"))
    for target, name in ((workflow, "build"), (workflow, "revise"), (manual, "capture")):
        monkeypatch.setattr(target, name, forbidden)
    root = tmp_path / "测试工程"
    store.initialize(root)
    return root


def metrics(folder):
    store.save(folder / "review" / "metrics.json", dict(
        count=2, views=[dict(name="private.jpg", xy=[[8.37, 5.42]])],
        skipped=[dict(id="P02", name="other.jpg", reason="multiple_faces")],
        coverage=dict(nose=dict(depth_supported=False), chin=dict(depth_supported=True)),
        credit="私密署名", beta=[12345],
    ))
    (folder / "review" / "index.html").write_text("test", encoding="utf8")
    return folder


def ready(root):
    folder = store.begin(root)
    store.save(folder / "reopen.json", dict(ok=True, run_id=store.load(folder / "run.json")["run_id"]))
    store.save(folder / "observations.json", [])
    (folder / "fit.npz").write_bytes(b"fixture")
    (folder / "head.blend").write_bytes(b"fixture")
    metrics(folder)
    store.checkpoint(folder, "review", ["reopen.json", "observations.json", "head.blend", "fit.npz"])
    store.finish(folder, recommend=folder.name == "v001")
    return folder


def test_help_and_missing_photos_without_runtime(tmp_path):
    root = tmp_path / "none"
    env = dict(os.environ, PORTRAIT_FIT_LAB=str(root), PYTHONIOENCODING="utf-8")
    for args, success in [(["--help"], True), (["new", "--project", str(root)], False)]:
        call = subprocess.run([sys.executable, "-S", "-B", str(ENTRY), *args], env=env,
                              encoding="utf8", capture_output=True, timeout=30)
        assert (call.returncode == 0) == success
        assert ("resume-check" if success else "--photos") in call.stdout + call.stderr
        assert "Traceback" not in call.stderr
    assert not root.exists()


def test_new_refuses_existing_files_empty_input_and_invalid_limits(project, tmp_path, capsys, monkeypatch):
    photo = tmp_path / "one.jpg"
    photo.write_bytes(b"synthetic")
    original = (project / "project.json").read_bytes()
    monkeypatch.setattr(observe, "observe", forbidden)
    empty = tmp_path / "empty"
    empty.mkdir()
    fresh = tmp_path / "new"
    for root, path, flags in [(project, photo, []), (fresh, empty, []),
                              (fresh, photo, ["--timeout", "nan"]), (fresh, photo, ["--resolution", 0])]:
        invoke(capsys, "new", "--project", root, "--photos", path, "--blender", sys.executable, *flags, ok=False)
    assert not fresh.exists()
    assert (project / "project.json").read_bytes() == original


def test_no_implicit_build_or_file_written_when_project_missing(project, tmp_path, capsys, monkeypatch):
    missing = tmp_path / "absent"
    monkeypatch.setattr(observe, "observe", forbidden)
    for verb, flags in [("check", ["--photos", tmp_path / "unused.png"]),
                        ("export", ["--out", tmp_path / "mesh"]), ("adopt", ["--version", "v001"])]:
        invoke(capsys, verb, "--project", missing, *flags, ok=False)
    assert not missing.exists()
    assert not (tmp_path / "mesh").exists()


def test_all_rejected_leaves_no_project_or_private_details(project, tmp_path, monkeypatch, capsys):
    bad = [dict(status="skip", reason="no_face"), dict(status="error", reason="OSError: private.jpg")]
    monkeypatch.setattr(observe, "observe", Mock(return_value=bad))
    root = tmp_path / "fresh"
    result = invoke(capsys, "new", "--project", root, "--photos", "broken.jpg", "private.jpg",
                    "--blender", sys.executable, ok=False)
    assert not root.exists() and result["skipped_count"] == 2
    assert "no_face" in str(result) and "private.jpg" not in str(result)


def test_new_directory_options_group_and_summary(project, tmp_path, monkeypatch, capsys):
    root, photos = tmp_path / "fresh", tmp_path / "inputs"
    photos.mkdir()
    for name in ["b.PNG", "a.jpg", "ignored.txt"]:
        (photos / name).write_bytes(b"test")
    options = photos / "settings.json"
    options.write_text('{"a.jpg":{"mirror":true,"group":"old"}}', encoding="utf-8-sig")
    rows = [dict(status="ok"), dict(status="skip", reason="multiple_faces")]
    detector = Mock(return_value=rows)
    monkeypatch.setattr(observe, "observe", detector)
    builder = Mock(return_value=metrics(tmp_path / "v001"))
    monkeypatch.setattr(workflow, "build", builder)
    monkeypatch.setenv("PORTRAIT_FIT_LAB", str(tmp_path / "wrong"))
    result = invoke(capsys, "--blender", sys.executable, "new", "--project", root, "--photos", photos,
                    "--options", options, "--group", "同组", "--lab", LAB, "--credit", "美术", "--timeout", 19)
    paths, model = detector.call_args.args
    assert list(map(Path, paths)) == [photos / "a.jpg", photos / "b.PNG"]
    assert model == LAB / "assets" / "face_landmarker.task"
    opts = {Path(k).name: v for k, v in detector.call_args.kwargs["options"].items()}
    assert opts == {"a.jpg": dict(mirror=True, group="同组"), "b.PNG": dict(group="同组")}
    builder.assert_called_once_with(root, rows, Path(sys.executable), timeout=19., resolution=800, credit="美术")
    assert result["version"] == "v001" and result["model"].endswith("head.blend")
    assert result["report"].endswith("index.html") and result["valid_views"] == 1
    assert result["skipped_count"] == 1 and result["depth_insufficient"] == ["nose"]
    assert "multiple_faces" in str(result)
    assert all(secret not in str(result) for secret in ("private.jpg", "other.jpg", "8.37", "12345", "私密署名"))


def test_check_compare_resume_and_export_without_blender(project, tmp_path, monkeypatch, capsys):
    first, second = ready(project), ready(project)
    protected = {p: store.digest(p) for p in project.rglob("*") if p.is_file()}
    rows = [dict(status="ok"), dict(status="skip", reason="multiple_faces")]
    detector = Mock(return_value=rows)
    monkeypatch.setattr(observe, "observe", detector)
    check = metrics(project / "checks" / "c0123456789ab")
    store.save(check / "result.json", dict(versions=["v001", "v002"], fresh_views=0, compared=1))
    compare = Mock(return_value=check)
    monkeypatch.setattr(workflow, "check", compare)
    for verb, flags in [("check", []), ("compare", ["--version", second.name, "--against", first.name])]:
        result = invoke(capsys, verb, "--project", project, "--photos", "1.jpg", "2.jpg", *flags)
        assert result["check_id"] == check.name and Path(result["check_dir"]) == check
        assert result["fresh_views"] == 0 and "model" not in result
        assert compare.call_args.args == (project, rows)
        assert compare.call_args.kwargs.get("compare_to") == ("v001" if flags else None)
        if flags:
            assert compare.call_args.kwargs["version"] == "v002"
    resume = Mock(return_value=check)
    monkeypatch.setattr(workflow, "resume_check", resume)
    invoke(capsys, "resume-check", "--project", project, "--check-id", check.name)
    assert resume.call_args.args == (project, check.name)
    out = tmp_path / "out"
    store.save(out / "manifest.json", dict(version="v002", vertices=10, quads=8))
    export = Mock(return_value=out)
    monkeypatch.setattr(workflow, "export_obj", export)
    result = invoke(capsys, "export", "--project", project, "--out", out, "--version", second.name)
    export.assert_called_once_with(project, out, version="v002")
    assert Path(result["model"]) == out / "head.obj"
    assert detector.call_count == 2
    assert all(store.digest(f) == d for f, d in protected.items())


def test_status_resume_revision_capture_and_decisions(project, tmp_path, monkeypatch, capsys):
    old = ready(project)
    interrupted = store.begin(project)
    store.checkpoint(interrupted, "observed")
    before = (interrupted / "run.json").read_bytes()
    check_id = "c123456789abc"
    store.save(project / "checks" / check_id / "freeze.json", dict(check_id=check_id))
    status = invoke(capsys, "status", "--project", project)
    assert interrupted.name in str(status["unfinished_versions"])
    assert check_id in status["unfinished_checks"]
    assert status["recommended"] == old.name and status["adopted"] is None
    new = ready(project)
    rows = [dict(status="ok")]
    monkeypatch.setattr(observe, "observe", Mock(return_value=rows))
    blender = Path(sys.executable)
    edited = tmp_path / "edit.blend"
    edited.write_bytes(b"saved working copy")
    for verb, flags, target, name, expected in [
        ("resume", ["--version", interrupted.name], workflow, "resume", (project, interrupted.name, blender)),
        ("revise", ["--photos", "input.jpg", "--version", old.name], workflow, "revise", (project, rows, blender)),
        ("capture", ["--edited", edited, "--version", old.name], manual, "capture", (project, edited, blender)),
    ]:
        action = Mock(return_value=new)
        monkeypatch.setattr(target, name, action)
        result = invoke(capsys, verb, "--project", project, "--blender", blender, *flags)
        assert result["version"] == new.name
        assert action.call_args.args == expected
        if verb == "resume":
            assert action.call_args.kwargs.get("resolution") is None
        else:
            assert action.call_args.kwargs["version"] == old.name
        assert store.state(project)["adopted"] is None
    assert (interrupted / "run.json").read_bytes() == before
    for action, folder in [("adopt", new), ("rollback", old)]:
        result = invoke(capsys, action, "--project", project, "--version", folder.name)
        assert result["version"] == store.state(project)["adopted"] == folder.name
        assert store.state(project)["history"][-1]["action"] == action


def test_missing_lab_doctor_is_read_only_and_reports_partial_state(capsys, tmp_path, monkeypatch):
    root = tmp_path / "missing"
    monkeypatch.setenv("BLENDER_EXE", str(root / "missing.exe"))
    result = invoke(capsys, "doctor", "--lab", root, ok=False)
    assert not root.exists()
    assert {"python", "detector", "head", "blender", "modules"} <= result.keys()


def test_cold_status_from_system_python(project):
    env = dict(os.environ, PYTHONIOENCODING="ascii", PORTRAIT_FIT_LAB=str(project / "absent"))
    env.pop("PYTHONPATH", None)
    cmd = [sys._base_executable, "-B", str(ENTRY), "status", "--lab", str(LAB), "--project", str(project)]
    call = subprocess.run(cmd, env=env, capture_output=True, encoding="utf8", timeout=30)
    assert call.returncode == 0, call.stderr
    assert json.loads(call.stdout)["message"] == "已读取工程记录"


def test_runtime_priority_and_restart_loop_guard(tmp_path, monkeypatch, capsys):
    from portrait_fit import cli

    entry = tmp_path / "repo" / "portrait-fit" / "scripts" / "portrait.py"
    monkeypatch.setattr(cli, "ENTRY", entry)
    for name in ("PORTRAIT_FIT_LAB", "BLENDER_EXE", "_PORTRAIT_FIT_RESTART"):
        monkeypatch.delenv(name, raising=False)
    args = cli._parse(["doctor"])
    assert cli._runtime(args)[0] == tmp_path / "PortraitFit-Lab"
    lab = tmp_path / "配置 lab"
    blender = tmp_path / "配置 blender.exe"
    store.save(entry.parents[1] / "runtime.json", dict(lab=str(lab), blender=str(blender)))
    assert cli._runtime(args) == (lab, blender)
    monkeypatch.setenv("PORTRAIT_FIT_LAB", str(tmp_path / "env"))
    monkeypatch.setenv("BLENDER_EXE", str(tmp_path / "env.exe"))
    assert cli._runtime(args) == (tmp_path / "env", tmp_path / "env.exe")
    target = cli.venv_python(lab)
    target.parent.mkdir(parents=True)
    target.touch()
    (lab / "venv" / "pyvenv.cfg").touch()
    command = ["doctor", "--lab", str(lab), "--blender", str(blender)]
    assert cli._runtime(cli._parse(command)) == (lab, blender)
    launch = Mock(return_value=SimpleNamespace(returncode=7, stdout="", stderr="private Python path"))
    monkeypatch.setattr(subprocess, "run", launch)
    result = invoke(capsys, *command, ok=False)
    assert "Python" in result["message"] and result["python"] is None
    assert result["modules"] == {} and not result["head"]
    assert launch.call_args.kwargs["capture_output"] is True
    argv = launch.call_args.args[0]
    assert argv[0] == str(target) and "-B" in argv and argv[-len(command):] == command
    monkeypatch.setenv("_PORTRAIT_FIT_RESTART", "1")
    assert "切换" in invoke(capsys, *command, ok=False)["message"]
    assert launch.call_count == 1


def test_doctor_validates_each_local_component(monkeypatch, capsys):
    from portrait_fit import cli, head

    monkeypatch.setattr(cli, "ensure_model", Mock())
    monkeypatch.setattr(cli.importlib, "import_module", lambda name: SimpleNamespace(__version__="1.0", SIFT_create=True))
    monkeypatch.setattr(head, "load_head", Mock(return_value=head.load_head()))
    probe = Mock(return_value=SimpleNamespace(stdout="Blender 5.3.1\nprivate build log"))
    monkeypatch.setattr(subprocess, "run", probe)
    result = invoke(capsys, "doctor", "--lab", LAB, "--blender", sys.executable)
    cli.ensure_model.assert_called_once_with(LAB, None, offline=True)
    head.load_head.assert_called_once_with()
    assert probe.call_args.args[0] == [sys.executable, "--version"]
    assert result["detector"] and result["head"] and result["blender"] == "5.3.1"
    assert result["modules"]["mediapipe"] == "1.0" and "private" not in str(result)


def test_blank_photo_does_not_scan_current_directory(project, capsys, monkeypatch):
    monkeypatch.setattr(observe, "observe", forbidden)
    result = invoke(capsys, "new", "--project", project / "tmp", "--photos", "",
                    "--blender", sys.executable, ok=False)
    assert "路径不能为空" in result["message"]


def test_rejected_build_excludes_blender_log_and_source_name(project, capsys, monkeypatch):
    monkeypatch.setattr(observe, "observe", Mock(return_value=[dict(status="ok")]))
    error = RuntimeError("Blender build 失败 (1)\nprivate.jpg\nxy=[13.17,14.9]")
    monkeypatch.setattr(workflow, "build", Mock(side_effect=error))
    result = invoke(capsys, "new", "--project", project / "tmp", "--photos", "private.jpg",
                    "--blender", sys.executable, ok=False)
    assert "Blender 建场失败" in result["message"]
    assert not any(s in str(result) for s in ("private", "13.17", "14.9"))


def test_argument_errors_never_quote_values_or_unknown_verbs(capsys):
    examples = (
        ["check", "--project", "A", "--photos", "x", "--timeout", "private.jpg"],
        ["private.jpg"], ["status", "--project", "A", "--private.jpg"],
        ["new", "--project", "A", "--photos", "x", "--resolution=人像13.17.jpg"],
    )
    for command in examples:
        result = invoke(capsys, *command, ok=False)
        assert all(value not in str(result) for value in ("private", "人像", "13.17", ".jpg"))


def test_errors_cannot_leak_chinese_paths_or_coordinates(project, capsys, monkeypatch):
    for message in ("无法处理 D:/某人/private.jpg [13.17, 14.9]",
                    "原图已变更或缺失，拒绝按同名替代。D:/某人/private.jpg [13.17, 14.9]"):
        monkeypatch.setattr(workflow, "export_obj", Mock(side_effect=ValueError(message)))
        result = invoke(capsys, "export", "--project", project, "--out", "out", ok=False)
        assert all(s not in str(result) for s in ("某人", "private.jpg", "13.17", "14.9"))
        if message.startswith("原图"):
            assert "原图已变更或缺失" in result["message"]


@pytest.mark.parametrize("args", [
    ["adopt", "--project", "A", "--version", "v001", "--version=v002"],
    ["adopt", "--project", "A", "--project", "B", "--version", "v001"],
    ["new", "--project", "A", "--photos", "X", "--photos", "Y"],
    ["--lab", "A", "status", "--lab=B", "--project", "P"],
    ["--blender=A", "doctor", "--blender", "B"],
    ["-h", "doctor", "--help"],
    ["adopt", "--proj", "A", "--version", "v002"],
    ["rollback", "--project", "A", "--ver", "v001"],
    ["--blen=A", "doctor"],
    ["compare", "--project", "A", "--photos", "x", "--version", "v002", "--against="],
    ["compare", "--project", "A", "--photos", "x", "--version=", "--against", "v001"],
    ["check", "--project", "A", "--photos", "x", "--version", " "],
])
def test_ambiguous_commands_stop_before_runtime_or_project_access(args, monkeypatch, capsys):
    from portrait_fit import cli
    monkeypatch.setattr(cli, "_runtime", forbidden)
    monkeypatch.setattr(store, "state", forbidden)
    invoke(capsys, *args, ok=False)


def test_old_blender_rejected_before_model_build_or_capture(tmp_path, monkeypatch, capsys):
    from portrait_fit import cli, head

    monkeypatch.setenv("PORTRAIT_FIT_LAB", str(LAB))
    monkeypatch.setattr(observe, "observe", forbidden)
    monkeypatch.setattr(cli, "ensure_model", Mock())
    monkeypatch.setattr(head, "load_head", Mock(return_value=head.load_head()))
    monkeypatch.setattr(cli.importlib, "import_module", lambda name: SimpleNamespace(__version__="1.0", SIFT_create=True))
    probe = Mock(return_value=SimpleNamespace(stdout="Blender 2.79 (sub 0)\nprivate log"))
    monkeypatch.setattr(subprocess, "run", probe)
    root = tmp_path / "fresh"
    other = tmp_path / "existing"
    store.initialize(other)
    monkeypatch.setattr(manual, "capture", forbidden)
    monkeypatch.setattr(workflow, "resume", forbidden)
    for command in (["doctor"], ["new", "--project", root, "--photos", "x.jpg"],
                    ["revise", "--project", other, "--photos", "x.jpg"],
                    ["resume", "--project", other, "--version", "v001"],
                    ["capture", "--project", other, "--edited", "fake.blend"]):
        result = invoke(capsys, *command, "--blender", sys.executable, ok=False)
        assert "4.3.0" in result["message"]
        assert "private" not in str(result)
    assert not root.exists()
    assert not list((other / "versions").iterdir())
    probe.return_value = SimpleNamespace(stdout="Blender 4.2.9\n")
    assert "4.3.0" in invoke(capsys, "doctor", "--blender", sys.executable, ok=False)["message"]
    probe.return_value = SimpleNamespace(stdout="Blender 4.3.0\n")
    assert invoke(capsys, "doctor", "--blender", sys.executable)["blender"] == "4.3.0"


def test_store_commands_need_no_runtime_or_configuration(project, monkeypatch, capsys):
    from portrait_fit import cli
    old, new = ready(project), ready(project)
    monkeypatch.setattr(cli, "_runtime", forbidden)
    monkeypatch.setattr(cli, "_restart", forbidden)
    for verb, folder in (("adopt", new), ("rollback", old)):
        invoke(capsys, verb, "--project", project, "--version", folder.name)
        assert invoke(capsys, "status", "--project", project)["adopted"] == folder.name


@pytest.fixture
def broken_lab(tmp_path, monkeypatch):
    from portrait_fit import cli
    root = tmp_path / "private-runtime"
    target = cli.venv_python(root)
    target.parent.mkdir(parents=True)
    target.touch()
    (root / "venv" / "pyvenv.cfg").touch()
    monkeypatch.delenv("_PORTRAIT_FIT_RESTART", raising=False)
    return root


@pytest.mark.parametrize("failure", [
    SimpleNamespace(returncode=103, stdout="", stderr="No Python at C:/private/user/python.exe"),
    SimpleNamespace(returncode=0, stdout='{"ok":true,"message":"private path"}', stderr=""),
    OSError("无法运行 C:/private/python.exe"),
])
def test_broken_venv_still_probes_detector_and_blender(broken_lab, failure, monkeypatch, capsys):
    from portrait_fit import cli
    monkeypatch.setattr(cli, "_probe_blender", Mock(return_value=("4.3.0", None)))
    monkeypatch.setattr(cli, "ensure_model", Mock())
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=[failure, failure]))
    for command in (["doctor"], ["export", "--project", "unused", "--out", "unused"]):
        result = invoke(capsys, *command, "--lab", broken_lab, ok=False)
        assert "private" not in str(result) and "Python" in result["message"]
        if command == ["doctor"]:
            assert result["python"] is None and result["modules"] == {}
            assert result["blender"] == "4.3.0" and result["detector"] and not result["head"]
    cli.ensure_model.assert_called_once_with(broken_lab, None, offline=True)
    cli._probe_blender.assert_called_once()


def test_only_recognized_child_result_passes_through_noisy_streams(broken_lab, monkeypatch, capsys):
    from portrait_fit import cli

    def run(command, **kwargs):
        assert kwargs["capture_output"]
        reply = dict(ok=True, message="正常", _handoff=kwargs["env"]["_PORTRAIT_FIT_RESTART"])
        text = "private path\n" + json.dumps(reply) + '\n{"ok":true,"message":"private log"}\n'
        return SimpleNamespace(returncode=0, stdout=text, stderr="private error")

    monkeypatch.setattr(subprocess, "run", run)
    assert invoke(capsys, "doctor", "--lab", broken_lab) == dict(ok=True, message="正常")


def test_library_noise_stays_out_of_user_output(project, capsys, monkeypatch):
    from portrait_fit import cli

    def noisy(*args, **kwargs):
        print("private path")
        print("private warning", file=sys.stderr)
        raise ValueError("private path")

    monkeypatch.setattr(workflow, "export_obj", noisy)
    assert cli.main(["export", "--project", str(project), "--out", "unused"]) != 0
    captured = capsys.readouterr()
    assert not captured.err and "private" not in captured.out
    assert json.loads(captured.out)["ok"] is False


def test_native_library_output_cannot_corrupt_cli_json():
    script = """
import os
from portrait_fit import cli
def noisy(*args):
    os.write(1, b'private stdout')
    os.write(2, b'private stderr')
    return dict(ok=True, message='done')
cli._run = noisy
raise SystemExit(cli.main(['doctor']))
"""
    env = dict(os.environ, PYTHONPATH=str(ENTRY.parent), PYTHONIOENCODING="utf-8")
    env.pop("_PORTRAIT_FIT_RESTART", None)
    call = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                          encoding="utf8", timeout=30, env=env)
    assert call.returncode == 0 and not call.stderr
    assert json.loads(call.stdout) == dict(ok=True, message="done")


def test_real_child_returns_one_error_record_without_internal_data(tmp_path):
    env = dict(os.environ, PYTHONIOENCODING="ascii")
    env.pop("_PORTRAIT_FIT_RESTART", None)
    env.pop("PYTHONPATH", None)
    cmd = [sys._base_executable, "-B", str(ENTRY), "export", "--lab", str(LAB),
           "--project", str(tmp_path / "missing"), "--out", str(tmp_path / "unused")]
    call = subprocess.run(cmd, env=env, capture_output=True, encoding="utf8", timeout=30)
    assert call.returncode == 1 and not call.stderr
    assert len(call.stdout.splitlines()) == 1
    result = json.loads(call.stdout)
    assert result["ok"] is False and "--project" in result["message"] and "_handoff" not in result
    assert not list(tmp_path.iterdir())
