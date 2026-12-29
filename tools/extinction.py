"""Compare NPW and neural extinction efficiencies at matched polarizations."""

import math
from collections import defaultdict

from npw.metrics import require


def read_qext(folder, pol):
    """Read exactly one extinction efficiency from ADDA's cross-section output."""
    require(pol in ("Y", "X"), "unknown incident polarization")
    lines = (folder / "out" / ("CrossSec-" + pol)).read_text().splitlines()
    values = [s for s in lines if s.partition("=")[0].strip() == "Qext"]
    require(len(values) == 1, f"missing or duplicate Qext for {pol}")
    value = float(values[0].partition("=")[2])
    require(math.isfinite(value), "invalid Qext")
    return value


def attach(data, folder):
    """Add outputs from a local benchmark after validating trial IDs with check_pairs."""
    for r in data:
        job = folder / r["case"] / f"repeat_{int(r['repeat'])}" / r["arm"]
        for pol in "YX":
            key = "qext_" + pol.lower()
            q = read_qext(job, pol)
            require(key not in r or q == float(r[key]), "Qext differs from the original output")
            r[key] = q


def matched(data):
    """Relative differences at a fixed particle, repeat and polarization.

    Compare measurements within each repeat. Neither solve is an exact reference.
    """
    pairs = defaultdict(dict)
    for r in data:
        for pol in ("y", "x"):
            pair = pairs[r["case"], int(r["repeat"]), pol]
            key = "qext_" + pol
            require(key in r and r[key] not in ("", None), f"missing {key}")
            v = float(r[key])
            require(math.isfinite(v) and v > 0, "expected positive Qext for this dielectric prism")
            require(r["arm"] not in pair, "duplicate Qext")
            pair[r["arm"]] = v
    result = {}
    for label, pair in pairs.items():
        require(set(pair) == {"npw", "neural"}, "incomplete Qext pair")
        delta = abs(pair["neural"] - pair["npw"]) / pair["npw"]
        require(math.isfinite(delta), "invalid Qext comparison")
        result[label] = delta
    return result


def differences(data):
    """Maximum relative difference per particle, over all repeats and polarizations."""
    result = {}
    for (case, _, _), delta in matched(data).items():
        result[case] = max(result.get(case, 0), delta)
    return result
