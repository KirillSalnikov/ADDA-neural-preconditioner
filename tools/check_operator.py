"""Independent NumPy reference for one native preconditioner application and solution checks."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from npw.case import kernel
from npw.experiment import load_cases
from npw.native import solve, write_json
from npw.predict import Particle, Predictor, digest, emit, memory_budget, solver_check

from .verify_results import require

# ADDA calculator.c, cubic LDR with propagation parallel to the z-axis.
B1 = 1.891531652987079651
B2 = -0.164846915087719473


def symbol(p):
    """Sum the eight images explicitly and invert the 3 by 3 blocks in Fourier space."""
    window, eta, b = p.rule
    grid = p.fft_grid
    image = np.zeros((*grid, 3, 3), np.complex128)
    eye = np.eye(3)
    for offsets in itertools.product((0, 1), repeat=3):
        coords = [
            np.arange(k, dtype=np.float64) - o * k for k, o in zip(grid, offsets, strict=True)
        ]
        r = np.stack(np.meshgrid(*coords, indexing="ij"), axis=-1)
        radius = np.linalg.norm(r, axis=-1)
        safe = np.where(radius > 0, radius, 1.0)
        unit = r / safe[..., None]
        kr = p.kd * safe
        weight = np.abs(r / grid)
        if window == "tri":
            weight = 1.0 - weight
        else:
            h = 0.5 * (1 + np.cos(np.pi * weight))
            weight = h + b * h * (1 - h) * (2 * h - 1)
        amplitude = np.prod(weight, axis=-1) * np.exp(1j * kr) / safe**3
        amplitude[radius == 0.0] = 0.0
        diagonal = kr**2 - 1.0 + 1j * kr
        radial = 3.0 - kr**2 - 3j * kr
        image += (amplitude * diagonal)[..., None, None] * eye
        image += (amplitude * radial)[..., None, None] * (unit[..., None] * unit[..., None, :])
    eps = p.case.n**2 * (1.0 + 1j * eta)
    cm = 3 / (4 * np.pi) * (eps - 1) / (eps + 2)
    alpha = cm / (1.0 - cm * ((B1 + B2 * eps) * p.kd**2 + 2j * p.kd**3 / 3))
    return np.linalg.inv(eye - alpha * np.fft.fftn(image, axes=(0, 1, 2)))


def apply(p, values, vector, inverse):
    """Apply (I+D)^T M_NPW (I+D) + S with a plain transpose."""
    d = values[:, :9].reshape(-1, 3, 3) + np.eye(3)
    s = values[:, 9:][:, [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
    ix = tuple(p.positions.T)
    field = np.zeros((*p.fft_grid, 3), dtype=np.complex128)
    field[ix] = np.einsum("nij,nj->ni", d, vector)
    a = np.fft.fftn(field, axes=(0, 1, 2))
    b = np.einsum("...ij,...j->...i", inverse, a)
    restricted = np.fft.ifftn(b, axes=(0, 1, 2))[ix]
    return np.einsum("nji,nj->ni", d, restricted) + np.einsum("nij,nj->ni", s, vector)


def fields(folder, pol):
    table = np.loadtxt(folder / "out" / ("IntField-" + pol), skiprows=1, ndmin=2)
    raw = table[:, 4:10]
    v = raw[:, ::2] + 1j * raw[:, 1::2]
    items = (folder / "out" / ("CrossSec-" + pol)).read_text().splitlines()
    q = float(next(x.split("=")[1] for x in items if x.startswith("Qext")))
    require(
        np.isfinite(table).all() and np.isfinite(q) and v.shape == (len(table), 3), "invalid fields"
    )
    return table[:, :3], v, q


def errors(ref, folder):
    result = {}
    for pol in "YX":
        x, v, q = fields(ref, pol)
        x1, v1, q1 = fields(folder, pol)
        require(np.array_equal(x, x1), "internal field order changed")
        result[pol] = dict(
            E=float(np.linalg.norm(v - v1) / np.linalg.norm(v)),
            Qext=abs(q - q1) / max(abs(q), 1.0e-14),
        )
    return result


def verify(c, folder, net, high=False):
    """Make four fresh solves on the identical lattice with fixed plans."""
    solver_check(c)
    p = Particle(c, kernel(c, high))
    if 2048 * np.prod(p.fft_grid) > memory_budget():
        raise MemoryError("choose a smaller grid for the explicit NumPy reference")
    folder = Path(folder).resolve()
    folder.mkdir(exist_ok=False, parents=True)
    values, gate = net.predict(p)
    actual = folder / "correction.npwb"
    null = folder / "zero.npwb"
    emit(actual, p, values)
    emit(null, p, np.zeros_like(values))
    report = dict(case=c.key, cells=p.n, rule=p.rule, gate=float(gate.mean()), arms={})
    for name, file, tol in (
        ("strict", None, 9),
        ("npw", None, 5),
        ("zero", null, 5),
        ("neural", actual, 5),
    ):
        trial = solve(
            folder / name, c, p.rule, file, eps=tol, fields=True, fixed=True, probe=name == "neural"
        )
        require(trial["ok"], f"failed {name} solve in {folder}")
        delta = errors(folder / "strict", folder / name)
        report["arms"][name] = dict(
            it=trial["it"], counts=trial["counts"], true=trial["true"], errors=delta
        )
        require(
            all(q["E"] < 2.0e-3 and q["Qext"] < 5.0e-4 for q in delta.values()),
            "field or extinction error above reference tolerance",
        )
    for f in ("IntField-Y", "IntField-X", "CrossSec-Y", "CrossSec-X"):
        require(
            digest(folder / "npw/out" / f) == digest(folder / "zero/out" / f),
            "zero correction changed solution",
        )
    require(
        report["arms"]["npw"]["counts"] == report["arms"]["zero"]["counts"],
        "zero correction changed iteration counts",
    )
    x, y = np.fromfile(folder / "neural/first_pair.bin", dtype="<c16").reshape(2, p.n, 3)
    predicted = apply(p, values, x, symbol(p))
    report["operator"] = float(np.linalg.norm(predicted - y) / np.linalg.norm(y))
    write_json(folder / "verified.json", report)
    require(report["operator"] < 1.0e-11, "native operator differs from independent implementation")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    p.add_argument("--high-index", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    with Predictor() as net:
        for c in load_cases(args.cases):
            q = verify(c, args.out / c.key, net, args.high_index)
            print(
                c.key,
                "operator",
                q["operator"],
                "learned",
                q["arms"]["neural"]["errors"],
                flush=True,
            )
