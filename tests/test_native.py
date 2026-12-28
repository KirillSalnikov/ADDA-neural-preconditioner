import json
import shlex
import subprocess
from dataclasses import replace

import numpy as np
import pytest

from npw.case import Case, kernel
from npw.experiment import Options, Session, benchmark, load_cases
from npw.native import invocation, parse_log, solve
from npw.predict import HEADER, RECORD, emit
from tools.check_operator import verify


def test_paired_commands_are_identical_except_block_file(prism, tmp_path):
    c = prism.case
    file = tmp_path / "a test.npwb"
    a, env = invocation(c, prism.rule)
    b, extra = invocation(c, prism.rule, file)
    assert a + ["-npw_blocks", str(file)] == b
    assert env == extra == {"ADDA_NPW_WINDOW_SHAPE": "-0.8"}
    for flag, val in (
        ("-iter", "bicg"),
        ("-eps", "5"),
        ("-init_field", "zero"),
        ("-sym", "no"),
        ("-pol", "ldr"),
        ("-int", "poi"),
    ):
        assert a[a.index(flag) + 1] == val
    assert "-recalc_resid" in a


def test_parser_needs_two_recomputed_residuals():
    stdout = "here we go, calc Y\nRE_014 = 1E-06\nhere we go, calc X\nRE_017 = 9E-06\n"
    first = "Final (recalculated) residual norm: 1E-06\n"
    last = "Final (recalculated) residual norm: 9E-06\n"
    end = "Total number of iterations: 31\nTotal wall time: 0.02\n"
    log = stdout.replace("here we go, calc X", first + "here we go, calc X") + last + end
    assert parse_log(log, stdout, 5, 0)["ok"]
    for bad in [
        stdout + first + last + end,
        log.replace("31", "32"),
        log.replace("0.02", "0"),
        log.replace("9E-06", "2E-05"),
        log.replace("calc X", "calc Y"),
        log.replace("recalculated", "cached"),
    ]:
        assert not parse_log(bad, stdout, 5, 0)["ok"]
    assert not parse_log(log, stdout, 5, 1)["ok"]


@pytest.mark.native
def test_e2e_real_solver_net_and_fields(tmp_path, prism, net, monkeypatch):
    work = tmp_path / "with spaces"
    monkeypatch.setenv("ADDA_NPW_WINDOW_SHAPE", "0.33")
    with Session(Options(fields=True)) as session:
        result = session.run(prism.case, work)
    assert result["ok"] and result["speed"] > 0
    assert list(result["tasks"]) == ["npw", "neural"]
    for name, q in result["tasks"].items():
        assert q["ok"] and len(q["true"]) == 2 and max(q["true"]) <= 1.0e-5
        assert q["it"] == sum(q["counts"])
        assert q["cells"] == prism.n
        assert (work / name / "out/IntField-Y").exists() and (
            work / name / "out/IntField-X"
        ).exists()
        assert q["extra_env"] == {"ADDA_NPW_WINDOW_SHAPE": "-0.8"}
    new = result["tasks"]["neural"]
    assert new["total_s"] == new["wall_adda"] + result["preparation"]["export_s"]
    assert "NPWBLK01 loaded" in (work / "neural/stdout.txt").read_text()


@pytest.mark.native
def test_export_runs_outside_project(tmp_path, prism):
    with Session() as session:
        r = session.run(prism.case, tmp_path / "output directory", "export")
    job = tmp_path / "external"
    job.mkdir()
    x = subprocess.run(
        shlex.split(r["command"]), cwd=job, capture_output=True, text=True, timeout=60
    )
    assert "NPWBLK01 loaded" in x.stdout
    assert parse_log((job / "out/log").read_text(), x.stdout, 5, x.returncode)["ok"]


@pytest.mark.native
def test_iteration_limit_is_not_a_speedup(tmp_path, prism):
    with Session(Options(limit=1)) as session:
        result = session.run(prism.case, tmp_path / "failed_pair")
    assert not result["ok"] and "speed" not in result and "it_ratio" not in result
    assert not any(row["ok"] for row in result["tasks"].values())


@pytest.mark.slow
@pytest.mark.native
@pytest.mark.parametrize(
    "shape,params,grid,n,dpl,high",
    [
        ("prism", (6, 1), 16, 3, 30, False),
        ("ellipsoid", (0.74, 1.15), 13, 2.5, 30, False),
        ("sphere", (), 12, 4, 15, True),
        ("box", (), 10, 4, 30, True),
        ("cylinder", (0.80,), 10, 2, 20, False),
        ("capsule", (0.7,), 10, 1.5, 30, False),
        ("plate", (0.45,), 11, 3.25, 27, False),
        ("bisphere", (1.1,), 10, 3.5, 25, False),
    ],
)
def test_end_to_end_operator_and_strict_fields(tmp_path, shape, params, grid, n, dpl, high, net):
    c = Case(shape, params, grid, n, dpl)
    r = verify(c, tmp_path / "verification", net, high=high)
    assert r["rule"] == kernel(c, high)
    if high:
        assert r["rule"] != kernel(c)
    assert 0 <= r["operator"] < 1.0e-11
    assert r["arms"]["npw"] == r["arms"]["zero"]
    assert max(r["arms"]["strict"]["true"]) <= 1.0e-9
    for x in r["arms"]["neural"]["errors"].values():
        assert x["E"] < 5.0e-5 and x["Qext"] < 5.0e-5


@pytest.mark.slow
@pytest.mark.native
def test_example_reduces_native_iterations(tmp_path, example):
    with Session(Options(fixed=True, fast=True)) as engine:
        result = engine.run(load_cases(example)[0], tmp_path / "compare")
    assert result["ok"]
    a, b = result["tasks"].values()
    # Complex-symmetric Krylov counts can vary slightly with FFTW and the CPU.
    assert 500 <= a["it"] <= 660 and 325 <= b["it"] <= 450
    assert result["it_ratio"] > 1.25


@pytest.mark.slow
@pytest.mark.native
def test_balanced_live_benchmark(tmp_path, prism):
    folder = tmp_path / "benchmark"
    r = benchmark(folder, [prism.case], Options(fast=True), 2)
    assert r["count"] == 1 and r["cases"][0]["repeats"] == 2
    assert r["max_true"] <= 1.0e-5 and r["new_s"] > r["prep_s"] > 0.0
    assert (folder / "trials.csv").exists()
    for i, order in enumerate([["npw", "neural"], ["neural", "npw"]]):
        path = folder / prism.case.key / f"repeat_{i}"
        assert list(json.loads((path / "summary.json").read_text())["tasks"]) == order
        assert not (path / "correction.npwb").exists()


@pytest.mark.slow
@pytest.mark.native
def test_native_rejects_bad_blocks(tmp_path, net, prism):
    p = prism
    c = p.case
    rule = kernel(c)
    file = tmp_path / "blocks.npwb"
    emit(file, p, net.predict(p)[0])
    payload = file.read_bytes()
    for name in ("length", "magic", "coord", "nan", "payload", "index", "dpl", "kernel", "no_npw"):
        data = bytearray(payload)
        r = np.frombuffer(data, dtype=RECORD, offset=HEADER.size)
        if name == "length":
            data = data[:-3]
        elif name == "magic":
            data[1] ^= 1
        elif name == "coord":
            r["coord"][1, 0] += 1
        elif name == "nan":
            r["val"][1, 2] = complex(float("nan"), 1.0)
        elif name == "payload":
            data[HEADER.size + 24] ^= 4
        if name in ("coord", "nan"):
            r["check"][1] = 0
            r["check"][1] = np.bitwise_xor.reduce(r[1:2].view("<u4"))
        bad = tmp_path / f"{name}.npwb"
        bad.write_bytes(data)
        q = replace(c, n=3.1) if name == "index" else replace(c, dpl=25) if name == "dpl" else c
        altered = ("tri", 0.05, 0.0) if name == "kernel" else rule
        args, _ = invocation(q, altered, bad, fixed=True)
        if name == "no_npw":
            args = args[: args.index("-precond_npw")] + args[-2:]
            job = tmp_path / name
            job.mkdir()
            result = subprocess.run(args, cwd=job, capture_output=True, text=True, timeout=30)
            assert result.returncode != 0 and "npw_blocks" in result.stdout + result.stderr
        else:
            result = solve(tmp_path / name, q, altered, bad, fixed=True, limit=1, timeout=30)
            assert result["rc"] != 0 and not result["ok"]
            assert "NPWBLK01" in (tmp_path / name / "stdout.txt").read_text()


@pytest.mark.native
@pytest.mark.slow
def test_all_three_cold_start_commands(tmp_path, prism):
    import csv

    from npw.case import choose
    from tools.cold import benchmark as cold_benchmark

    case = replace(prism.case, dpl=15)
    assert choose(prism.case, "cpu_bf16")["arm"] == "analytical"
    assert choose(case, "cpu_bf16")["arm"] == "neural"
    folder = tmp_path / "cold"
    results = cold_benchmark(folder, [case, prism.case])
    with (folder / "trials.csv").open(newline="") as stream:
        trials = list(csv.DictReader(stream))
    assert len(trials) == 18
    assert sum(r["selected"] == "neural" for r in trials) == 6
    assert all(float(r["elapsed_s"]) >= float(r["adda_s"]) > 0 for r in trials)
    assert {q["arm"] for q in trials} == {"npw", "auto", "fast"}
    digests = {q["sha256"] for q in trials if q["selected"] == "neural"}
    assert len(digests) == 1 and len(digests.pop()) == 64
    for mode in ("auto", "fast"):
        assert results[mode]["max_true"] <= 1e-5
        assert results[mode]["speed_sums"] > 0


@pytest.mark.native
def test_process_timeout_never_counts_as_success(tmp_path, prism):
    out = tmp_path / "timed_out"
    record = solve(out, prism.case, prism.rule, timeout=1e-7)
    assert not record["ok"] and record["rc"] == -1
    assert json.loads((out / "result.json").read_text())["rc"] == -1
    assert "total_s" not in record
    with pytest.raises(ValueError, match="timeout"):
        solve(tmp_path / "bad", prism.case, prism.rule, timeout=0)


@pytest.mark.native
@pytest.mark.cuda
def test_cuda_blocks_solve_both_polarizations_in_adda(tmp_path, example):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    case = load_cases(example)[0]
    with Session(Options(device="cuda")) as engine:
        result = engine.run(case, tmp_path / "cuda_compare")
    assert result["ok"] and result["it_ratio"] > 1.15
    assert result["preparation"]["export_s"] > 0
    for job in result["tasks"].values():
        assert job["cells"] == result["preparation"]["cells"]
        assert len(job["true"]) == 2 and max(job["true"]) <= 1e-5
    assert result["tasks"]["neural"]["blocks"] and not result["tasks"]["npw"]["blocks"]
