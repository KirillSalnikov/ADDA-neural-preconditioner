"""Run verified, independent ADDA jobs. Only the network may persist across cases."""

import csv
import json
import os
import shlex
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .case import WEIGHTS, Case, choose, kernel
from .checkpoints import Journal, locked, runtime
from .metrics import check_pairs, measurement
from .native import FIXED, SOLVER, export, invocation, solve, write_json
from .predict import Predictor, digest, solver_check


@dataclass(frozen=True)
class Options:
    high_index: bool = False
    layout: str = "original"
    fast: bool = False
    device: str = "cpu"
    fixed: bool = False
    fields: bool = False
    limit: int = 15000
    timeout: float = 86400.0


class Session:
    def __init__(self, options=Options()):
        self.opt = options
        self.net = None
        self.loaded = 0.0

    def load(self):
        if self.net is None:
            start = time.perf_counter()
            self.net = Predictor(layout=self.opt.layout, fast=self.opt.fast, device=self.opt.device)
            self.loaded = time.perf_counter() - start
        return self.net

    def close(self):
        if self.net is not None:
            self.net.close()
            self.net = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def run(self, c, dest, mode="compare", *, reverse=False):
        if mode not in ("compare", "auto", "analytical", "neural", "export"):
            raise ValueError("unknown mode")
        start = time.perf_counter()
        opt = self.opt
        solver_check(c)
        rule = kernel(c, opt.high_index)
        info = dict(
            case=c.key, input=asdict(c), options=asdict(opt), rule=rule, mode=mode, tasks={}
        )
        if mode == "auto":
            if opt.fixed or opt.device != "cpu":
                raise ValueError("automatic routing was fitted to the production CPU solver only")
            info["route"] = choose(c, opt.layout, opt.high_index)
            mode = info["route"]["arm"]
        dest = Path(dest).resolve()
        dest.mkdir(exist_ok=False, parents=True)
        block = dest / "correction.npwb"
        if mode != "analytical":
            try:
                reused = self.net is not None
                net = self.load()
                info["model_load_s"] = 0.0 if reused else self.loaded
                info["weights"] = net.meta["array_sha256"]
                info["preparation"] = export(block, net, c, rule)
            except MemoryError as error:
                if "route" not in info:
                    raise
                self.close()
                info["route"].update(fallback=True, reason=str(error))
                mode = "analytical"
        if mode == "export":
            args, env = invocation(
                c, rule, block, fields=opt.fields, fixed=opt.fixed, limit=opt.limit
            )
            blocked = {"ADDA_NPW_SYM_PRODUCT", "ADDA_NPW_WINDOW_SHAPE", "ADDA_NPW_PROBE"}
            blocked.update(k for k in os.environ if k.startswith(("ADDA_", "NPW_")))
            info["command"] = shlex.join(
                [
                    "env",
                    *(part for k in sorted(blocked) for part in ("-u", k)),
                    *(f"{k}={v}" for k, v in env.items()),
                    *args,
                ]
            )
            info["ok"] = True
        else:
            names = (
                ["npw", "neural"]
                if mode == "compare"
                else ["npw" if mode == "analytical" else "neural"]
            )
            if reverse:
                names.reverse()
            for name in names:
                result = solve(
                    dest / name,
                    c,
                    rule,
                    block if name == "neural" else None,
                    fields=opt.fields,
                    fixed=opt.fixed,
                    limit=opt.limit,
                    timeout=opt.timeout,
                )
                setup = info["preparation"]["export_s"] if name == "neural" else 0.0
                if result["ok"]:
                    result["total_s"] = result["wall_adda"] + setup
                info["tasks"][name] = result
                if "route" in info and name == "neural" and not result["ok"]:
                    info["route"]["fallback"] = True
                    names.append("npw")
            if "route" in info:
                info["route"]["used"] = names[-1]
                info["ok"] = info["tasks"][names[-1]]["ok"]
            else:
                info["ok"] = all(r["ok"] for r in info["tasks"].values())
            if mode == "compare" and info["ok"]:
                left, right = info["tasks"]["npw"], info["tasks"]["neural"]
                info["speed"] = left["total_s"] / right["total_s"]
                info["it_ratio"] = left["it"] / right["it"]
        info["elapsed_s"] = time.perf_counter() - start
        write_json(dest / "summary.json", info)
        return info


def load_cases(path):
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, list) or not raw:
        raise ValueError("expected a nonempty JSON array of case objects")
    cases = [Case(**obj) for obj in raw]
    if len({c.key for c in cases}) != len(cases):
        raise ValueError("duplicate or ambiguous case name")
    return cases


def benchmark(folder, cases, opt, repeats=2, *, resume=False):
    if repeats < 2 or repeats % 2:
        raise ValueError("balanced measurements require an even positive repeat count")
    dest = Path(folder).resolve()
    if not cases or len({c.key for c in cases}) != len(cases):
        raise ValueError("a benchmark needs distinct cases")
    records = []
    config = dict(
        repeats=repeats,
        options=asdict(opt),
        inputs=[asdict(c) for c in cases],
        weights=digest(WEIGHTS / "model.npz"),
        solver=digest(FIXED if opt.fixed else SOLVER),
        runtime=runtime(opt),
    )
    with locked(dest, resume), Session(opt) as engine:
        journal = Journal(dest, config, resume)
        if resume:
            print(f"Verified {journal.previous} saved pairs. Resuming in {dest}", flush=True)
        journal.begin()
        engine.load()
        # Exclude first-use initialization in both arms. Charge every measured export.
        warm = Case("ellipsoid", (0.81, 1.12), 12, 2.5, 30)
        if not engine.run(warm, journal.attempt / "warmup")["ok"]:
            raise RuntimeError("warm-up did not converge")
        for i, c in enumerate(cases):
            for j in range(repeats):
                trial = journal.trial(engine, c, i, j)
                if trial["ok"]:
                    for k, (arm, row) in enumerate(trial["tasks"].items()):
                        records.append(measurement(c, j, k, arm, row, trial["preparation"]))
            print(f"{i + 1}/{len(cases)}  {c.key}", flush=True)
        if journal.state["failed"]:
            raise RuntimeError(f"failed pairs retained in {dest}. No aggregate reported.")
        summary = check_pairs(records, [c.key for c in cases], repeats, ("npw", "neural"))
        summary.update(model_load_s=engine.loaded, config=config, starts=journal.state["starts"])
        tmp = journal.attempt / "trials.csv.tmp"
        with tmp.open("x", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(records)
        previous = dest / "trials.csv"
        if previous.exists() and digest(tmp) != digest(previous):
            raise ValueError("existing trials.csv differs from the verified records")
        tmp.replace(previous)
        write_json(dest / "summary.json", summary)
        return summary
