"""Time complete, independent CPU processes. One fresh process per arm and particle."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from npw.case import ROOT, choose, kernel
from npw.experiment import load_cases
from npw.metrics import aggregate, check_pairs, require
from npw.native import SOLVER, invocation, parse_log, write_json
from npw.predict import BUILD, digest, solver_check


def run_trial(folder, c, arm):
    folder.mkdir(parents=True, exist_ok=False)
    rule = kernel(c)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ADDA_", "NPW_"))}
    env.update(
        OMP_NUM_THREADS="3",
        MKL_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if arm == "npw":
        args, extra = invocation(c, rule)
        env.update(extra)
        work = folder
    else:
        args = [
            sys.executable,
            "-m",
            "npw",
            "solve",
            "--mode",
            "auto",
            "--bf16",
            "--shape",
            c.shape,
            "--params",
            *map(str, c.params),
            "--grid",
            str(c.grid),
            "--n",
            str(c.n),
            "--dpl",
            str(c.dpl),
            "--out",
            str(folder / "cli"),
        ]
        if arm == "fast":
            args.append("--fast")
        work = ROOT
    start = time.perf_counter()
    task = subprocess.run(args, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - start
    (folder / "process.txt").write_bytes(task.stdout)
    require(task.returncode == 0, f"{c.key} {arm} failed. Inspect {folder}")
    route = "npw"
    fingerprint = ""
    if arm == "npw":
        result = parse_log(
            (folder / "out/log").read_text(), task.stdout.decode(), 5, task.returncode
        )
    else:
        report = json.loads((folder / "cli/summary.json").read_text())
        route = report["route"]["used"]
        require(
            report["case"] == c.key
            and tuple(report["rule"]) == rule
            and report["ok"]
            and not report["route"].get("fallback"),
            "unexpected command output or retry",
        )
        result = report["tasks"][route]
        if route == "neural":
            fingerprint = report["preparation"]["block_sha256"]
            (folder / "cli/correction.npwb").unlink()
    require(
        result["ok"] and max(result["true"]) <= 1.0e-5, "a solve failed the true residual check"
    )
    return dict(
        case=c.key,
        arm=arm,
        selected=route,
        elapsed_s=elapsed,
        adda_s=result["wall_adda"],
        it_y=result["counts"][0],
        it_x=result["counts"][1],
        true_y=result["true"][0],
        true_x=result["true"][1],
        sha256=fingerprint,
    )


def stats(trials, inputs):
    # Every elapsed_s includes start and exit. Never add the export time twice.
    by_case = {c.key: c for c in inputs}
    records = []
    fingerprints = {}
    for r in trials:
        c = by_case[r["case"]]
        expected = "npw"
        if r["arm"] != "npw" and choose(c, "cpu_bf16")["arm"] == "neural":
            expected = "neural"
        require(r["selected"] == expected, "incorrect automatic choice")
        if expected == "neural":
            require(
                len(r["sha256"]) == 64
                and fingerprints.setdefault(c.key, r["sha256"]) == r["sha256"],
                "CPU predictors disagree",
            )
        else:
            require(r["sha256"] == "", "unexpected block export")
        elapsed = float(r["elapsed_s"])
        require(elapsed >= float(r["adda_s"]) > 0, "invalid observed time")
        records.append(dict(r, wall_s=elapsed, prep_s=0.0))
    check_pairs(records, by_case, 3, ("npw", "auto", "fast"), candidate="fast", elapsed=True)
    return {arm: aggregate(records, candidate=arm, elapsed=True) for arm in ("auto", "fast")}


def benchmark(out, inputs):
    out = Path(out).resolve()
    files = [SOLVER, BUILD / "bridge.so", BUILD / "traced/manifest.json"]
    require(all(p.is_file() for p in files), "run make fast first")
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "config.json",
        dict(
            files={str(p.relative_to(ROOT)): digest(p) for p in files},
            inputs=[c.key for c in inputs],
            repeats=3,
        ),
    )
    records = []
    for i, c in enumerate(inputs):
        solver_check(c)
        arms = ["npw", "auto", "fast"][:: 1 if i % 2 == 0 else -1]
        for j in range(3):
            k = (i + j) % 3
            for order, arm in enumerate(arms[k:] + arms[:k]):
                r = run_trial(out / c.key / f"repeat_{j}" / arm, c, arm)
                records.append(dict(r, repeat=j, order=order))
        write_json(
            out / "progress.json", dict(completed=i + 1, total=len(inputs), solves=len(records))
        )
        print(i + 1, "/", len(inputs), c.key, flush=True)
    result = stats(records, inputs)
    write_json(out / "summary.json", result)
    with (out / "trials.csv").open("x", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    for arm, q in benchmark(args.out, load_cases(args.cases)).items():
        print(f"{arm}   {q['base_s']:.3f} / {q['new_s']:.3f} s   ratio {q['speed_sums']:.4f}x")
