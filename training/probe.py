"""Repeat a complete 26-solve training experiment on one selected particle."""

import argparse
from pathlib import Path

import numpy as np
import torch

from npw.case import kernel
from npw.features import coefficients
from npw.native import solve, write_json
from npw.network import add_boundary, calibrate
from npw.predict import Particle, Predictor, digest, emit

from .design import perturbations
from .records import SEEDS, particles, responses


@torch.no_grad()
def measure(folder, stage, index):
    panel = particles(stage)
    if not 0 <= index < len(panel):
        raise ValueError(f"index must be between 0 and {len(panel) - 1}")
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    counts, _, origin = responses(stage)
    c = panel[index]
    p = Particle(c, kernel(c))
    points = perturbations(SEEDS[stage], index, origin[index], 6)
    with Predictor(threads=1) as net:
        data = tuple(torch.from_numpy(x) for x in net.encode(p))
        frozen = net.engine.head.fields(*data)
    basis = torch.from_numpy(coefficients(p.positions))
    jobs = list(range(-1, len(points)))
    np.random.default_rng([SEEDS[stage], index, 9132]).shuffle(jobs)
    report = dict(case=c.key, stage=stage, index=index, measurements=[], max_count_difference=0)
    for j in jobs:
        path = None
        name = "npw" if j < 0 else f"probe_{j:02d}"
        if j >= 0:
            theta = torch.from_numpy(points[j])
            values = calibrate(*frozen, theta[:12])
            d, s, _ = add_boundary(*values, basis, theta[12:])
            path = folder / f"{name}.npwb"
            emit(path, p, torch.cat((d, s), dim=1).numpy())
        result = solve(folder / name, c, p.rule, path, fixed=True)
        if not result["ok"]:
            raise RuntimeError(f"failed probe {name}, see {folder / name}")
        expected = counts[index, j + 1]
        delta = int(np.max(np.abs(expected - result["counts"])))
        report["max_count_difference"] = max(report["max_count_difference"], delta)
        report["measurements"].append(
            dict(
                arm=name,
                counts=result["counts"],
                expected=expected.tolist(),
                true=result["true"],
                sha256=digest(path) if path else None,
            )
        )
        write_json(folder / "summary.json", report)
        if path is not None:
            path.unlink()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round", type=int, choices=(1, 2), required=True)
    p.add_argument("--index", type=int, required=True, help="zero-based index within the round")
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    args = p.parse_args()
    report = measure(args.out, args.round, args.index)
    print(f"{report['case']}   {len(report['measurements'])} complete solves")
    print("Maximum absolute iteration difference per polarization", report["max_count_difference"])
