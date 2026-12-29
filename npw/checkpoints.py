"""Restart a benchmark only at a verified boundary between complete pairs."""

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .case import ROOT, WEIGHTS, Case
from .native import write_json
from .predict import BUILD, digest


def runtime(options):
    """Fingerprint the measurement code, auxiliary libraries and configuration."""
    files = [*Path(__file__).parent.glob("*.py"), *WEIGHTS.glob("*.json"), BUILD / "project.so"]
    if options.fast:
        files += [BUILD / "traced/manifest.json"]
    cpu = Path("/proc/cpuinfo").read_text().splitlines()
    model = next(
        (line.split(":", 1)[1].strip() for line in cpu if line.startswith("model name")), None
    )
    if options.device == "cuda":
        from torch import cuda

        if not cuda.is_available():
            raise RuntimeError("CUDA is unavailable, choose CPU inference")
        gpu = cuda.get_device_name()
    else:
        gpu = None
    return dict(
        cpu=model,
        gpu=gpu,
        versions={lib: version(lib) for lib in ("numpy", "scipy", "torch")},
        files={str(f.relative_to(ROOT)): digest(f) for f in sorted(files)},
    )


@contextmanager
def locked(folder, resume):
    if not resume:
        folder.mkdir(parents=True, exist_ok=False)
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another benchmark is writing to this directory") from exc
        yield
    finally:
        os.close(fd)


def fingerprint(path, fields):
    files = [path / "summary.json"]
    for arm in ("npw", "neural"):
        files.extend(
            path / arm / f
            for f in ("stdout.txt", "result.json", "out/log", "out/CrossSec-Y", "out/CrossSec-X")
        )
        if fields:
            files.extend(path / arm / "out" / f"IntField-{pol}" for pol in "YX")
    return hashlib.sha256("".join(digest(f) for f in files).encode("ascii")).hexdigest()


class Journal:
    def __init__(self, dest, config, resume):
        self.dest = dest
        self.progress = dest / "progress.json"
        self.fields = config["options"]["fields"]
        self.repeats = config["repeats"]
        cfg = dest / "config.json"
        if resume:
            if (dest / "summary.json").exists():
                raise ValueError("benchmark already completed, use a new directory")
            self.state = json.loads(self.progress.read_text())
            if self.state.get("config_sha256") != digest(cfg) or json.loads(
                cfg.read_text()
            ) != json.loads(json.dumps(config)):
                raise ValueError("benchmark settings, files or host changed, use a new directory")
            if self.state["failed"]:
                raise RuntimeError("failed pairs cannot be removed by resuming")
        else:
            write_json(cfg, config)
            self.state = dict(
                config_sha256=digest(cfg),
                done=0,
                cases=len(config["inputs"]),
                signatures=[],
                failed=[],
                starts=[],
            )
        self.previous = len(self.state["signatures"])
        if (
            self.previous > len(config["inputs"]) * self.repeats
            or self.state["done"] != self.previous // self.repeats
            or self.state["cases"] != len(config["inputs"])
        ):
            raise ValueError("invalid number of saved pairs")
        # Check the whole prefix before writing anything or loading the model.
        self.saved = []
        for index, expected in enumerate(self.state["signatures"]):
            i, j = divmod(index, self.repeats)
            c = Case(**config["inputs"][i])
            path = dest / c.key / f"repeat_{j}"
            if fingerprint(path, self.fields) != expected:
                raise ValueError(f"saved results changed for {c.key} repeat {j}")
            self.saved.append(json.loads((path / "summary.json").read_text()))
        self.attempt = dest / f"resume_{len(self.state['starts']):03d}" if resume else dest

    def begin(self):
        self.state["starts"].append(
            dict(utc=datetime.now(timezone.utc).isoformat(), pairs=self.previous)
        )
        write_json(self.progress, self.state)

    def trial(self, engine, c, i, j):
        path = self.dest / c.key / f"repeat_{j}"
        index = i * self.repeats + j
        if index < self.previous:
            return self.saved[index]
        if self.attempt != self.dest and path.exists():
            for record in (
                path / "summary.json",
                path / "npw/result.json",
                path / "neural/result.json",
            ):
                if record.exists() and not json.loads(record.read_text())["ok"]:
                    raise RuntimeError(f"failed calculation in {path}, use a new directory")
            backup = self.attempt / "interrupted" / c.key / path.name
            backup.parent.mkdir(parents=True, exist_ok=True)
            path.rename(backup)
        result = engine.run(c, path, reverse=bool((i + j) % 2))
        if not result["ok"]:
            self.state["failed"].append(dict(case=c.key, repeat=j))
        self.state["signatures"].append(fingerprint(path, self.fields) if result["ok"] else None)
        self.state["done"] = (index + 1) // self.repeats
        write_json(self.progress, self.state)
        (path / "correction.npwb").unlink()
        return result
