"""Run one fresh, verifiable native ADDA process per arm."""

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

from .case import ROOT
from .predict import Particle, digest, emit

SOLVER = ROOT / "vendor/adda/src/seq/adda"
FIXED = ROOT / "build/fixed/src/seq/adda"


def write_json(path, value):
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(raw, encoding="utf-8")
    tmp.replace(path)


def export(path, net, c, rule):
    """Time geometry, network, projections and writing including fsync."""
    start = time.perf_counter()
    geo = Particle(c, rule)
    values, gate = net.predict(geo)
    predicted = time.perf_counter()
    size = emit(path, geo, values)
    saved = time.perf_counter()
    return dict(
        case=c.key,
        cells=geo.n,
        box=geo.box,
        fft_grid=geo.fft_grid,
        bytes=size,
        gate=float(gate.mean()),
        block_sha256=digest(path),
        predict_s=predicted - start,
        write_s=saved - predicted,
        export_s=saved - start,
    )


def invocation(c, rule, blocks=None, *, eps=5, limit=15000, fields=False, fixed=False):
    """Only the block-file flag may differ inside a paired solve."""
    if not isinstance(eps, int) or not 1 <= eps <= 14 or limit < 1:
        raise ValueError("invalid exponent or iteration count")
    w, eta, b = rule
    if w not in ("tri", "hann") or not 0 <= eta < 10 or not -1 <= b <= 3 or (w == "tri" and b != 0):
        raise ValueError("invalid NPW specification")
    exe = FIXED if fixed else SOLVER
    args = [
        str(exe),
        "-shape",
        c.shape,
        *map(str, c.params),
        "-m",
        str(c.n),
        "0",
        "-grid",
        str(c.grid),
        "-dpl",
        str(c.dpl),
        "-int",
        "poi",
        "-pol",
        "ldr",
        "-iter",
        "bicg",
        "-eps",
        str(eps),
        "-recalc_resid",
        "-sym",
        "no",
        "-dir",
        "out",
        "-maxiter",
        str(limit),
        "-init_field",
        "zero",
        "-precond_npw",
        str(eta),
        w,
    ]
    env = {}
    if b:
        args.append("-precond_npw_match")
        env["ADDA_NPW_WINDOW_SHAPE"] = str(b)
    if blocks is not None:
        args += ["-npw_blocks", str(Path(blocks).resolve())]
    if fields:
        args.append("-store_int_field")
    return args, env


def parse_log(log, stdout, eps, code):
    def number(label, kind=float):
        match = re.search(re.escape(label) + r":\s*([\d.eE+-]+)", log)
        return kind(match[1]) if match else None

    sections = re.split(r"here we go, calc [XY]", log)[1:]
    final = [
        re.findall(r"Final \(recalculated\) residual norm:\s*([\d.eE+-]+)", q) for q in sections
    ]
    true = [float(x) for q in final for x in q]
    traces = re.split(r"here we go, calc [XY]", stdout)[1:]
    by_pol = [re.findall(r"\bRE_(\d+) =\s*([\d.eE+-]+)", t) for t in traces]
    counts = [int(q[-1][0]) if q else None for q in by_pol]
    iterations = number("Total number of iterations", int)
    wall = number("Total wall time")
    valid = (
        code == 0
        and re.findall(r"here we go, calc ([XY])", stdout) == ["Y", "X"]
        and re.findall(r"here we go, calc ([XY])", log) == ["Y", "X"]
        and all(len(q) == 1 for q in final)
        and len(true) == len(counts) == 2
        and all(0 <= v <= 10.0 ** (-eps) for v in true)
        and all(isinstance(n, int) and n > 0 for n in counts)
        and sum(counts) == iterations
        and wall is not None
        and math.isfinite(wall)
        and wall > 0
    )
    return dict(
        ok=valid,
        rc=code,
        true=true,
        counts=counts,
        it=iterations,
        wall_adda=wall,
        products=number("Total number of matrix-vector products", int),
        iteration_s=number("Internal fields"),
        cells=number("Total number of occupied dipoles", int),
    )


def solve(
    folder,
    c,
    rule,
    blocks=None,
    *,
    eps=5,
    limit=15000,
    fields=False,
    fixed=False,
    timeout=86400,
    probe=False,
):
    args, extra = invocation(c, rule, blocks, eps=eps, limit=limit, fields=fields, fixed=fixed)
    if not Path(args[0]).is_file():
        raise FileNotFoundError("missing ADDA binary, run " + ("make fixed" if fixed else "make"))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("invalid process timeout")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ADDA_", "NPW_"))}
    env.update(extra)
    folder = Path(folder).resolve()
    if probe:
        if blocks is None:
            raise ValueError("the operator probe needs local blocks")
        env["ADDA_NPW_PROBE"] = str(folder / "first_pair.bin")
    folder.mkdir(exist_ok=False, parents=True)
    file = folder / "stdout.txt"
    with file.open("x") as stream:
        start = time.perf_counter()
        try:
            code = subprocess.run(
                args,
                cwd=folder,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            code = -1
        elapsed = time.perf_counter() - start
    stdout = file.read_text(errors="replace")
    f = folder / "out/log"
    log = f.read_text(errors="replace") if f.exists() else ""
    r = parse_log(log, stdout, eps, code)
    r.update(
        case=c.key,
        rule=rule,
        blocks=blocks is not None,
        eps=eps,
        limit=limit,
        wall=elapsed,
        args=args,
        extra_env=extra,
    )
    if not r["ok"]:
        r["diagnostic"] = stdout[-600:]
    write_json(folder / "result.json", r)
    return r
