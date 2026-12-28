"""Case specification, shared NPW parameters and optional pre-solve CPU routing."""

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .geometry import adda_box, adda_fft_grid, adda_positions

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
SHAPES = ("sphere", "box", "ellipsoid", "prism", "cylinder", "capsule", "plate", "bisphere")


@dataclass(frozen=True)
class Case:
    shape: str
    params: tuple
    grid: int
    n: float
    dpl: float
    ranks: int = 1

    def __post_init__(self):
        if not isinstance(self.params, (list, tuple)) or any(
            type(x) not in (float, int) for x in (self.n, self.dpl, *self.params)
        ):
            raise ValueError("numeric material and shape parameters are required")
        if not (
            math.isfinite(self.n)
            and self.n > 1
            and self.dpl > 0
            and math.isfinite(self.dpl)
            and isinstance(self.grid, int)
            and 2 <= self.grid <= 65535
            and type(self.ranks) is int
            and self.ranks == 1
        ):
            raise ValueError(f"invalid material or size {self}")
        if any(
            not math.isfinite(x) or x < 0 or (x == 0 and self.shape not in ("bisphere", "capsule"))
            for x in self.params
        ):
            raise ValueError("invalid shape ratios")
        if self.shape not in SHAPES:
            raise ValueError(f"unknown shape {self.shape}")
        box = adda_box(self.shape, self.params, self.grid)
        # Reject grids that cannot fit the signed 32-bit ADDA FFT indices.
        if (
            min(box) < 1
            or max(box) > 65535
            or math.prod(box) * 48 >= 2**31
            or math.prod(adda_fft_grid(box)) * 6 >= 2**31
        ):
            raise ValueError("invalid or oversized FFT lattice")
        object.__setattr__(self, "params", tuple(self.params))

    @property
    def kd(self):
        return 2 * math.pi / self.dpl

    @property
    def key(self):
        return "_".join(
            [
                self.shape,
                *[f"{a:g}" for a in self.params],
                f"g{self.grid}",
                f"n{self.n:g}",
                f"d{self.dpl:g}",
                f"r{self.ranks}",
            ]
        )


@lru_cache(maxsize=3)
def read_policy(path):
    data = json.loads(Path(path).read_text())
    if not data:
        raise ValueError("empty calibration")
    return data


def policy(c, path=WEIGHTS / "rules.json"):
    # Never choose using the held-out wave counts or timings.
    a = read_policy(str(path))
    key = f"{c.n:g}_{c.dpl:g}"
    if key in a:
        return tuple(a[key]["rule"])
    best = min(
        a.values(), key=lambda r: ((c.n - r["n"]) / 0.5) ** 2 + ((c.dpl - r["dpl"]) / 5) ** 2
    )
    return tuple(best["rule"])


def material_key(c):
    # No rounding of n or DPL here. Do not extend the tuning to nearby values.
    if c.n == 4.0 and c.dpl in (15.0, 30.0):
        return "4_" + str(int(c.dpl))
    return None


def common(c, profile=None):
    standard = policy(c)
    if profile is None or material_key(c) is None:
        return standard
    key = material_key(c)
    record = profile["rules"][key]
    if tuple(record["default"]) != standard:
        raise ValueError(f"baseline rule changed for {key}")
    return tuple(record["chosen"])


VERSION = "resident-adda-time-v1"
SCALARS = [
    "constant",
    "index",
    "index2",
    "kd",
    "kd2",
    "index_kd",
    "occupancy",
    "index_occupancy",
    "kd_occupancy",
    "size",
    "index_size",
    "aspect",
    "surface",
    "index_surface",
    "log_grid",
    "index_log_grid",
    "kd_log_grid",
    "index2_kd",
    "index_kd2",
]


def inputs(c):
    points, box = adda_positions(c.shape, c.params, c.grid)
    dims = np.ptp(points, axis=0) + 1
    grid = np.zeros(tuple(dims), np.uint8)
    grid[tuple((points - points.min(axis=0)).T)] = 1
    # Number of exposed faces scaled by volume^(2/3). Use no shape labels.
    area = 6 * len(points)
    for axis in range(3):
        front = np.swapaxes(grid, 0, axis)
        area -= 2 * int(np.count_nonzero(front[1:] & front[:-1]))
    surface = float(np.clip(area / len(points) ** (2.0 / 3) - 6.0, -0.25, 3.0))
    n = (c.n - 2.75) / 1.25
    d = (30.0 / c.dpl - 1.5) * 2.0
    f = (len(points) / int(np.prod(dims)) - 0.76) * 4
    s = float(np.clip(math.log(len(points) ** (1 / 3) / 19.0), -0.5, 0.5) * 2.0)
    a = float(np.min(dims) / np.max(dims))
    return np.array(
        [1.0, n, n * n, d, d * d, n * d, f, n * f, d * f, s, n * s, a, surface, n * surface],
        dtype=np.float64,
    )


def xrow(c):
    x = inputs(c)
    n = x[1]
    d = x[3]
    size = np.clip(3.2 * math.log(c.grid / 22.0), -1.0, 1.0)
    return np.clip(np.r_[x, size, n * size, d * size, n * n * d, n * d * d], -3.0, 3.0)


def decide(c, meta):
    if meta.get("version") != VERSION or meta["columns"] != SCALARS:
        raise ValueError("unrecognized time model")
    if not (1.5 <= c.n <= 4.0 and 15 <= c.dpl <= 30 and 16 <= c.grid <= 128 and c.ranks == 1):
        return dict(arm="analytical", reason="outside the physical range")
    coef = np.asarray(meta["coefficients"], dtype=np.float64)
    if coef.shape != (len(SCALARS), 2) or not np.isfinite(coef).all():
        raise ValueError("invalid calibration weights")
    speed, ratio = np.exp(np.clip(xrow(c) @ coef, -2.0, 2.0))
    lo, hi = meta["range"]
    unseen = c.shape not in meta["families"] or not lo <= c.grid <= hi
    t = meta["margin"]
    k = meta["count_margin"]
    if not (1.0 < t <= 2.0 and 1.0 < k <= 2.0):
        raise ValueError("unapproved margin")
    return dict(
        arm="neural" if speed >= t and ratio >= k else "analytical",
        predicted_iteration_ratio=float(ratio),
        predicted_resident_speed=float(speed),
        extrapolated=bool(unseen),
        time_margin=t,
        count_margin=k,
    )


def choose(c, layout="original", high=False):
    key = "route" + ("_high" if high else "") + ("_bf16" if layout == "cpu_bf16" else "")
    gate = read_policy(WEIGHTS / "routes.json")[key]
    if gate["settings"]["layout"] != layout:
        raise ValueError("unsupported route layout")
    return decide(c, gate)


def kernel(c, high=False):
    return common(c, read_policy(WEIGHTS / "high.json") if high else None)
