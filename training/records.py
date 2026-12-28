"""Training measurements and particle definitions. Requires only NumPy."""

import json
from pathlib import Path

import numpy as np

from npw.case import Case
from npw.metrics import require

HERE = Path(__file__).resolve().parent
SEEDS = {1: 828864, 2: 913695}


def particles(stage):
    raw = json.loads((HERE / "cases.json").read_text())
    require(len(raw) == 384 and all(row["round"] in SEEDS for row in raw), "invalid training index")
    panel = [
        Case(**{k: v for k, v in row.items() if k != "round"})
        for row in raw
        if row["round"] == stage
    ]
    require(len(panel) == 192 and stage in SEEDS, "expected 192 particles per round")
    return panel


def responses(stage):
    with np.load(HERE / "responses.npz", allow_pickle=False) as file:
        counts = file[f"counts_{stage}"]
        errors = file[f"residuals_{stage}"]
        origin = file[f"origin_{stage}"]
    require(
        counts.shape == errors.shape == (192, 26, 2) and origin.shape == (192, 24),
        "missing probe measurements",
    )
    require(
        np.issubdtype(counts.dtype, np.integer) and counts.min() > 0 and counts.max() <= 15000,
        "invalid iteration count",
    )
    require(
        np.isfinite(errors).all() and errors.min() >= 0 and errors.max() <= 1.0e-5,
        "invalid true residual in training data",
    )
    require(np.isfinite(origin).all(), "invalid central point")
    return counts, errors, origin
