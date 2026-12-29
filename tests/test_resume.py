"""Interrupt the driver between two native solves. Keep verified pairs only."""

import csv
import json
from pathlib import Path

import pytest

import npw.experiment as experiment
from npw.__main__ import main
from npw.checkpoints import locked
from npw.experiment import Options, benchmark


@pytest.fixture
def interrupted(tmp_path, monkeypatch, prism):
    case = prism.case
    dest = tmp_path / "partial"
    native = experiment.solve

    def stop_between_arms(folder, *args, **kwargs):
        # The second repeat has the neural arm first.
        if folder.parts[-2:] == ("repeat_1", "npw"):
            raise KeyboardInterrupt
        return native(folder, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(experiment, "solve", stop_between_arms)
        with pytest.raises(KeyboardInterrupt):
            benchmark(dest, [case], Options(fields=True))
    assert not (dest / "summary.json").exists() and not (dest / "trials.csv").exists()
    state = json.loads((dest / "progress.json").read_text())
    assert len(state["signatures"]) == 1 and not state["failed"]
    assert state["done"] == 0
    return dest, case


@pytest.mark.native
def test_cli_resume_only_replays_interrupted_pair(interrupted, tmp_path, monkeypatch):
    from dataclasses import asdict

    dest, c = interrupted
    case = tmp_path / "particle.json"
    case.write_text(json.dumps([asdict(c)]))
    cmd = ["benchmark", "--out", str(dest), "--cases", str(case), "--fields", "--resume"]
    raw = Path(c.key) / "repeat_1" / "neural" / "out" / "log"
    saved = (dest / raw).read_bytes()
    first = dest / c.key / "repeat_0/summary.json"
    original = first.read_bytes()
    calls = []
    actual = experiment.solve

    def track(folder, *args, **kwargs):
        calls.append(folder.relative_to(dest))
        return actual(folder, *args, **kwargs)

    monkeypatch.setattr(experiment, "solve", track)
    assert main(cmd) == 0
    assert [str(q) for q in calls] == [
        "resume_001/warmup/npw",
        "resume_001/warmup/neural",
        f"{c.key}/repeat_1/neural",
        f"{c.key}/repeat_1/npw",
    ]
    assert (dest / "resume_001/interrupted" / raw).read_bytes() == saved
    assert first.read_bytes() == original
    report = json.loads((dest / "summary.json").read_text())
    assert [x["pairs"] for x in report["starts"]] == [0, 1]
    assert report["max_true"] <= 1e-5 and report["count"] == 1
    with (dest / "trials.csv").open(newline="") as stream:
        assert [x["arm"] for x in csv.DictReader(stream)] == ["npw", "neural", "neural", "npw"]
    with pytest.raises(ValueError, match="already completed"):
        main(cmd)


@pytest.mark.native
def test_resume_rejects_changed_settings_logs_and_fields(interrupted, monkeypatch):
    path, c = interrupted
    progress = path / "progress.json"
    initial = progress.read_bytes()
    monkeypatch.setattr(experiment.Session, "load", lambda self: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError, match="changed"):
        benchmark(path, [c], Options(), resume=True)
    with pytest.raises(ValueError, match="changed"):
        benchmark(path, [c], Options(fields=True), repeats=4, resume=True)
    original_digest = experiment.digest
    for changed in ("model.npz", "adda"):
        with monkeypatch.context() as m:
            m.setattr(
                experiment,
                "digest",
                lambda f: "0" * 64 if f.name == changed else original_digest(f),
            )
            with pytest.raises(ValueError, match="changed"):
                benchmark(path, [c], Options(fields=True), resume=True)
    for name in ("summary.json", "npw/out/log", "neural/out/CrossSec-X", "neural/out/IntField-Y"):
        original = path / c.key / "repeat_0" / name
        payload = original.read_bytes()
        original.write_bytes(payload + b" ")
        with pytest.raises(ValueError, match="saved results changed"):
            benchmark(path, [c], Options(fields=True), resume=True)
        original.write_bytes(payload)
    assert initial == progress.read_bytes()


@pytest.mark.native
def test_resume_preserves_failed_trial(interrupted):
    path, c = interrupted
    file = path / c.key / "repeat_1/neural/result.json"
    file.write_text('{"ok":false}')
    with pytest.raises(RuntimeError, match="failed calculation"):
        benchmark(path, [c], Options(fields=True), resume=True)
    assert file.read_text() == '{"ok":false}' and not (path / "summary.json").exists()


def test_exclusive_benchmark_directory(tmp_path):
    folder = tmp_path / "active"
    with locked(folder, False):
        with pytest.raises(RuntimeError, match="another benchmark"), locked(folder, True):
            pytest.fail("a second writer acquired the directory")
    with locked(folder, True):
        assert folder.is_dir()


def test_resume_needs_existing_explicit_path(tmp_path):
    args = ["benchmark", "--resume", "--cases", "results/example.json"]
    for extra in ([], ["--out", str(tmp_path / "absent")]):
        with pytest.raises(SystemExit) as exc:
            main(args + extra)
        assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_cli_interrupt_reports_recovery(monkeypatch, tmp_path, capsys, example):
    def interrupt(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(experiment.Session, "load", interrupt)
    dest = tmp_path / "interrupted on startup"
    args = ["benchmark", "--cases", str(example), "--out", str(dest)]
    assert main(args) == 130 and (dest / "progress.json").exists()
    message = capsys.readouterr().err
    assert "--resume" in message and str(dest) in message


@pytest.mark.native
def test_invalid_progress_does_not_advance_the_cursor(interrupted):
    dest, c = interrupted
    progress = dest / "progress.json"
    state = json.loads(progress.read_text())
    state["done"] = 1  # Only the first of two pairs was committed.
    progress.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="number of saved pairs"):
        benchmark(dest, [c], Options(fields=True), resume=True)
    assert json.loads(progress.read_text()) == state
    assert not (dest / "summary.json").exists()
