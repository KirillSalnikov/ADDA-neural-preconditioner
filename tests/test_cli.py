import json
import subprocess
import sys

import pytest

from npw.__main__ import main
from npw.experiment import Options, Session


def test_cli_refuses_unsafe_combinations(tmp_path):
    args = "compare --shape sphere --grid 8 --n 3 --dpl 30".split()
    with pytest.raises(SystemExit) as exc:
        main(args + ["--fast", "--device", "cuda"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(args + ["--out", str(tmp_path)])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_no_auto_with_incompatible_time_model(prism, tmp_path):
    for opts in (Options(device="cuda"), Options(fixed=True)):
        with Session(opts) as engine, pytest.raises(ValueError, match="routing"):
            engine.run(prism.case, tmp_path / "bad", "auto")
    assert not list(tmp_path.iterdir())


@pytest.mark.native
def test_subprocess_analytical_does_not_import_torch(tmp_path):
    out = tmp_path / "analytical"
    args = "solve --shape plate --params 0.45 --grid 16 --n 1.5 --dpl 30".split()
    program = "from npw.__main__ import main\nimport sys\ncode=main()\nassert 'torch' not in sys.modules\nsys.exit(code)"
    job = subprocess.run(
        [sys.executable, "-c", program, *args, "--out", str(out)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert job.returncode == 0, job.stderr
    q = json.loads((out / "summary.json").read_text())
    assert q["ok"] and q["route"]["arm"] == "analytical" and "preparation" not in q


@pytest.mark.native
def test_batch_and_preparation_accounting(tmp_path):
    spec = tmp_path / "cases.json"
    spec.write_text(
        json.dumps([dict(shape="prism", params=[6, 1], grid=12, n=n, dpl=30) for n in (2, 2.5)])
    )
    out = tmp_path / "batch"
    assert main(["batch", "--cases", str(spec), "--mode", "neural", "--out", str(out)]) == 0
    q = json.loads((out / "summary.json").read_text())
    assert q["completed"] == q["cases"] == 2 and q["ok"]
    first, last = q["rows"]
    assert first["model_load_s"] > 0 and last["model_load_s"] == 0
    assert first["preparation"]["block_sha256"] != last["preparation"]["block_sha256"]
    assert (out / "0000/neural/out/log").is_file() and (out / "0001/neural/out/log").is_file()


def test_neural_failure_retries_identical_npw(monkeypatch, prism, tmp_path):
    import npw.experiment as app

    seen = []

    def mock_solve(folder, c, rule, blocks=None, **opts):
        seen.append((c, rule, blocks is not None, opts["limit"]))
        return dict(ok=blocks is None, wall_adda=0.3)

    monkeypatch.setattr(app, "solve", mock_solve)
    monkeypatch.setattr(app, "choose", lambda *a: dict(arm="neural"))
    with Session() as engine:
        q = engine.run(prism.case, tmp_path / "retry", "auto")
    assert q["ok"] and q["route"]["used"] == "npw" and q["route"]["fallback"]
    assert seen == [(prism.case, prism.rule, x, 15000) for x in (True, False)]
    assert not q["tasks"]["neural"]["ok"] and "speed" not in q


def test_auto_memory_fallback_does_not_change_explicit_modes(monkeypatch, prism, tmp_path):
    import npw.experiment as app

    def oom(*args, **opts):
        raise MemoryError("low workspace")

    def mock_solve(folder, c, rule, blocks=None, **opts):
        assert blocks is None and rule == prism.rule
        return dict(ok=True, wall_adda=0.3)

    monkeypatch.setattr(app, "solve", mock_solve)
    monkeypatch.setattr(app, "choose", lambda *a: dict(arm="neural"))
    monkeypatch.setattr(app.Session, "load", oom)
    with Session() as engine:
        record = engine.run(prism.case, tmp_path / "low-memory", "auto")
        assert record["ok"] and record["route"]["used"] == "npw" and record["route"]["fallback"]
        assert record["route"]["reason"] == "low workspace"
        with pytest.raises(MemoryError):
            engine.run(prism.case, tmp_path / "explicit", "compare")


@pytest.mark.slow
def test_fast_neural_export_avoids_python_torch(tmp_path):
    out = tmp_path / "fast blocks"
    arguments = "export --fast --bf16 --shape prism --params 6 1 --grid 16 --n 3 --dpl 30".split()
    script = """from npw.__main__ import main
import sys
code = main()
assert 'torch' not in sys.modules
sys.exit(code)
"""
    job = subprocess.run(
        [sys.executable, "-c", script, *arguments, "--out", str(out)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert job.returncode == 0, job.stderr
    q = json.loads((out / "summary.json").read_text())
    assert q["ok"] and q["preparation"]["cells"] == 3520
    assert (out / "correction.npwb").stat().st_size == 128 + 3520 * 256


def test_audit_and_offline_report_need_only_numpy(tmp_path):
    script = """import sys
from pathlib import Path
from tools import verify_results as verify
from tools.explore import write
verify.report()
write(Path(sys.argv[1]), "ru")
for dependency in ('torch', 'scipy', 'matplotlib'):
    assert dependency not in sys.modules
"""
    report = tmp_path / "check.html"
    job = subprocess.run(
        [sys.executable, "-c", script, str(report)], capture_output=True, text=True, timeout=60
    )
    assert job.returncode == 0, job.stderr
    assert report.is_file() and "9,984" in job.stdout


@pytest.mark.native
def test_cli_compare_export_and_failed_solve(tmp_path, capsys):
    args = "--shape prism --params 6 1 --grid 12 --n 3 --dpl 30".split()
    assert main(["compare", *args, "--out", str(tmp_path / "compare")]) == 0
    captured = capsys.readouterr()
    assert "Speedup" in captured.out and "Iteration ratio" in captured.out
    assert main(["export", *args, "--out", str(tmp_path / "export")]) == 0
    assert "-npw_blocks" in capsys.readouterr().out
    assert main(["solve", *args, "--limit", "1", "--out", str(tmp_path / "fail")]) == 2
    captured = capsys.readouterr()
    assert "failed" in captured.err and "Speedup" not in captured.out


@pytest.mark.native
@pytest.mark.slow
def test_benchmark_never_averages_a_partial_case(tmp_path):
    spec = tmp_path / "batch.json"
    spec.write_text(json.dumps([dict(shape="prism", params=[6, 1], grid=16, n=4, dpl=30)]))
    dest = tmp_path / "trials"
    args = ["benchmark", "--cases", str(spec), "--out", str(dest), "--limit", "100", "--fixed"]
    with pytest.raises(RuntimeError, match="failed pairs"):
        main(args)
    progress = json.loads((dest / "progress.json").read_text())
    assert len(progress["failed"]) == 2 and progress["done"] == 1
    assert not (dest / "trials.csv").exists() and not (dest / "summary.json").exists()
    assert len(list(dest.glob("prism_*/repeat_*/summary.json"))) == 2
    with pytest.raises(RuntimeError, match="failed pairs cannot be removed"):
        main([*args, "--resume"])
    assert json.loads((dest / "progress.json").read_text()) == progress
