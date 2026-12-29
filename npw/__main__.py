"""Command-line entry point for the ADDA NPW + U-Net release."""

import argparse
import math
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .case import ROOT, SHAPES, Case
from .experiment import Options, Session, benchmark, load_cases
from .native import write_json


def parser():
    p = argparse.ArgumentParser(
        prog="python -m npw", description="Neural corrections to analytical NPW in native ADDA"
    )
    subs = p.add_subparsers(dest="action", required=True)
    for name, description in (
        ("compare", "compare NPW and neural NPW with identical solver settings"),
        ("solve", "solve one scattering problem"),
        ("export", "write reusable local blocks and the matching ADDA command"),
        ("batch", "solve a list of particles, loading the network once"),
        ("benchmark", "measure a JSON panel with alternating execution order"),
    ):
        q = subs.add_parser(name, help=description, description=description)
        if name in ("batch", "benchmark"):
            q.add_argument("--cases", type=Path, required=True, help="JSON array of particles")
        else:
            q.add_argument("--shape", required=True, choices=SHAPES)
            q.add_argument(
                "--params", type=float, nargs="*", default=[], help="ADDA shape parameters"
            )
            q.add_argument(
                "--grid", type=int, required=True, help="dipole count across the x bounding box"
            )
            q.add_argument("--n", type=float, required=True, help="real relative refractive index")
            q.add_argument(
                "--dpl", type=float, required=True, help="dipoles per wavelength in the host medium"
            )
        if name in ("solve", "batch"):
            q.add_argument("--mode", choices=("auto", "analytical", "neural"), default="auto")
        if name == "benchmark":
            q.add_argument("--repeats", type=int, default=2, help="even number of trials per arm")
            q.add_argument(
                "--resume",
                action="store_true",
                help="reuse verified pairs from an interrupted benchmark in --out",
            )
        q.add_argument(
            "--out", type=Path, help="new results folder, defaults to a unique folder under run/"
        )
        q.add_argument("--fields", action="store_true", help="also retain the internal fields")
        q.add_argument("--fast", action="store_true", help="load CPU graphs prepared by make fast")
        q.add_argument(
            "--bf16", action="store_true", help="BF16 convolutions on CPU, solver still complex128"
        )
        q.add_argument(
            "--device", choices=("cpu", "cuda"), default="cpu", help="U-Net convolutions only"
        )
        q.add_argument("--fixed", action="store_true", help="fixed FFTW plans from make fixed")
        q.add_argument(
            "--high-index",
            action="store_true",
            help="alternate common NPW damping for n=4 at DPL 15 or 30",
        )
        q.add_argument(
            "--limit", type=int, default=15000, help="iteration cap for each polarization"
        )
        q.add_argument("--timeout", type=float, default=86400.0, help="seconds per ADDA process")
    return p


def show(info):
    print(info["case"], "NPW", *info["rule"])
    if "route" in info:
        print("selected", info["route"]["arm"], "used", info["route"]["used"])
    for arm, q in info["tasks"].items():
        if q["ok"]:
            print(
                f"  {arm:<8} Y/X {q['counts']}   max true residual {max(q['true']):.4g}   "
                f"ADDA + export {q['total_s']:.4f} s"
            )
        else:
            print(arm, "failed", q.get("diagnostic", ""), file=sys.stderr)
    if "speed" in info:
        print(f"  Speedup {info['speed']:.3f}x with a resident model, including block preparation")
        print(f"  Iteration ratio {info['it_ratio']:.3f}x")
    if "preparation" in info:
        print(
            f"  Model load {info['model_load_s']:.4f} s   export {info['preparation']['export_s']:.4f} s"
        )
    if "command" in info:
        print("Run from an empty directory")
        print(info["command"])


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if (
        a.limit < 1
        or a.timeout <= 0
        or not math.isfinite(a.timeout)
        or (a.device == "cuda" and (a.bf16 or a.fast))
    ):
        p.error("check timeout, iteration cap and CPU-only fast or BF16 flags")
    options = Options(
        a.high_index,
        "cpu_bf16" if a.bf16 else "original",
        a.fast,
        a.device,
        a.fixed,
        a.fields,
        a.limit,
        a.timeout,
    )
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    dest = (a.out or ROOT / "run" / (a.action + "_" + suffix)).resolve()
    if getattr(a, "resume", False):
        if not a.out or not dest.is_dir():
            p.error("--resume requires the interrupted benchmark directory in --out")
    elif dest.exists():
        p.error(f"output already exists, choose a new directory ({dest})")
    print("Results", dest, flush=True)
    if a.action == "benchmark":
        try:
            r = benchmark(dest, load_cases(a.cases), options, a.repeats, resume=a.resume)
        except KeyboardInterrupt:
            print("Benchmark interrupted.", file=sys.stderr)
            if (dest / "progress.json").exists() and not (dest / "summary.json").exists():
                print(
                    "Repeat the same command with --resume and --out",
                    shlex.quote(str(dest)),
                    file=sys.stderr,
                )
            return 130
        print(
            f"{r['count']} cases   geometric mean {r['speed_geomean']:.3f}x   "
            f"ratio of sums {r['speed_sums']:.3f}x   wins {r['speed_wins']}"
        )
        return 0
    with Session(options) as job:
        if a.action == "batch":
            start = time.perf_counter()
            cases = load_cases(a.cases)
            dest.mkdir(parents=True, exist_ok=False)
            rows = []
            for i, c in enumerate(cases):
                row = job.run(c, dest / f"{i:04d}", a.mode)
                rows.append(row)
                show(row)
                write_json(
                    dest / "summary.json",
                    dict(
                        cases=len(cases),
                        completed=len(rows),
                        elapsed_s=time.perf_counter() - start,
                        rows=rows,
                        ok=len(rows) == len(cases) and all(s["ok"] for s in rows),
                    ),
                )
            return 0 if all(s["ok"] for s in rows) else 2
        c = Case(a.shape, tuple(a.params), a.grid, a.n, a.dpl)
        row = job.run(c, dest, a.mode if a.action == "solve" else a.action)
        show(row)
        return 0 if row["ok"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, MemoryError) as err:
        print(f"NPW error — {err}", file=sys.stderr)
        raise SystemExit(2) from err
