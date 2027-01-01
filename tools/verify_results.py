"""Rebuild all CPU statistics from named cases and individual ADDA measurements.

No model import, Torch, compiler or GPU is needed to audit the results.
"""

import csv
import hashlib
import itertools
import json
import math
import re
import statistics
from collections import Counter, defaultdict

import numpy as np

from npw.case import ROOT, Case
from npw.geometry import adda_positions
from npw.metrics import aggregate, check_pairs, require
from npw.predict import digest, metadata
from training.records import SEEDS, particles, responses

from .cold import stats as cold_stats
from .extinction import matched

DATA = ROOT / "results"
PAIR = ("npw", "neural")
THREE = ("npw", "previous", "neural")
# Trial identifiers, particle list, repetitions per arm, expected arms.
SERIES = {
    "main": ("main", 3, THREE),
    "pinned": ("main", 3, THREE),
    "fixed": ("main", 3, THREE),
    "release": ("main", 2, PAIR),
    "bf16": ("main", 4, PAIR),
    "high": ("high", 4, PAIR),
    "high_default": ("high", 4, PAIR),
    "high_bf16": ("high", 4, PAIR),
    "prism30": ("prism30", 2, PAIR),
    "prism15": ("prism15", 2, PAIR),
    "scaling": ("scaling", 2, PAIR),
}
ABLATIONS = (
    "npw",
    "unet",
    "unet_calibration",
    "unet_surface",
    "full",
    "without_maps",
    "D_only",
    "S_only",
)


def check_files():
    files = {
        str(f.relative_to(ROOT)): f
        for name in ("weights", "results", "training", "tests")
        for f in (ROOT / name).iterdir()
        if f.suffix in (".json", ".csv", ".npz")
    }
    manifest = (ROOT / "SHA256SUMS").read_text().splitlines()
    require(len(manifest) == len(files), "missing or unexpected numerical artifacts")
    for line in manifest:
        checksum, path = line.split("  ", 1)
        require(path in files and digest(files.pop(path)) == checksum, f"changed artifact {path}")
    require(not files, "incomplete release manifest")


def cases(panel):
    raw = json.loads((DATA / (panel + ".json")).read_text())
    result = [Case(**x) for x in raw]
    require(result and len(set(c.key for c in result)) == len(result), f"duplicate case in {panel}")
    return {c.key: c for c in result}


def rows(label):
    with (DATA / (label + ".csv")).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def panel(name):
    key, repeats, arms = SERIES[name]
    return check_pairs(rows(name), cases(key), repeats, arms)


def mask_id(c):
    """Translation-, reflection- and axis-permutation-invariant lattice identity."""
    xyz, _ = adda_positions(c.shape, c.params, c.grid)
    xyz -= xyz.min(axis=0)
    dims = tuple(xyz.max(axis=0) + 1)
    dense = np.zeros(dims, dtype=bool)
    dense[tuple(xyz.T)] = True
    ordered = tuple(sorted(dims))
    variants = []
    for axes in itertools.permutations(range(3)):
        u = dense.transpose(axes)
        if u.shape != ordered:
            continue
        for a, b, d in itertools.product((1, -1), repeat=3):
            variants.append(np.packbits(u[::a, ::b, ::d], bitorder="big").tobytes())
    return len(xyz), ordered, hashlib.sha256(min(variants)).hexdigest()


def check_cases():
    sets = {k: cases(k) for k in ("main", "high", "large", "transfer")}
    main = {mask_id(c) for c in sets["main"].values()}
    high = defaultdict(set)
    for c in sets["high"].values():
        require(c.n == 4, "unexpected high-index condition")
        high[mask_id(c)].add(c.dpl)
    require(len(main) == len(sets["main"]) == 17, "expected 17 distinct main masks")
    require(
        len(high) == 8 and all(x == {15, 30} for x in high.values()) and len(sets["high"]) == 16,
        "expected two DPLs on each of eight masks",
    )
    require(main.isdisjoint(high), "high and main share a mask")
    require(
        set(cases("scaling"))
        == {Case("prism", (6, 1), g, 3, 30).key for g in (40, 48, 64, 72, 96, 128)},
        "the size series must keep index, aspect ratio and DPL fixed",
    )
    for dpl in (15, 30):
        label = f"prism{dpl}"
        if label not in SERIES:
            continue
        expected = {
            Case("prism", (6, 1), g, n, dpl).key
            for g, n in itertools.product(range(16, 37, 4), (1.5, 2, 2.5, 3, 3.5, 4))
        }
        require(set(cases(label)) == expected, "missing or unexpected heatmap cell")
    sets["high_default"] = sets["high"]
    table = rows("blocks")
    require(
        Counter((s["panel"], s["case"]) for s in table)
        == Counter((k, c) for k, case_set in sets.items() for c in case_set),
        "incorrect block index",
    )
    for r in table:
        require(
            all(re.fullmatch(r"[a-f0-9]{64}", r[key]) for key in ("fp32", "bf16")),
            f"invalid block fingerprint {r['case']}",
        )
    return main, set(high)


def selection():
    """Recreate the iteration-based development score before inspecting held-out cases."""
    with (ROOT / "training/selection.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    ids = set()
    for r in rows:
        c = Case(
            r["shape"], json.loads(r["params"]), int(r["grid"]), float(r["n"]), float(r["dpl"])
        )
        require(
            c.key == r["case"] and 0 <= float(r["max_true"]) <= 1.0e-5, "unverified development run"
        )
        ids.add(mask_id(c))
    require(len(rows) == len(ids) == 32, "expected 32 development particles")
    scores = {}
    for name in ("unet", "round1", "round2", "runner_up"):
        ratios = [math.log(int(r["npw"]) / int(r[name])) for r in rows]
        score = math.exp(math.fsum(v + 0.35 * min(v, 0.0) for v in ratios) / len(rows))
        scores[name] = dict(
            total=sum(int(r[name]) for r in rows), score=score, wins=sum(v > 0 for v in ratios)
        )
    require(
        max(scores, key=lambda k: scores[k]["score"]) == "round2", "selected checkpoint changed"
    )
    return ids, scores


def check_training(reserved):
    """Rebuild the lattice split without Torch, including alternate orientations."""
    holdout = reserved | {
        mask_id(c) for name in ("large", "transfer") for c in cases(name).values()
    }
    all_masks, configurations = set(), set()
    solves = 0
    for stage in SEEDS:
        masks = set()
        counts, _, _ = responses(stage)
        solves += counts.shape[0] * counts.shape[1]
        for c in particles(stage):
            mask = mask_id(c)
            require(mask not in holdout and mask not in masks, f"invalid training mask {c.key}")
            masks.add(mask)
            inputs = (mask, c.n, c.dpl)
            require(inputs not in configurations, f"repeated training configuration {c.key}")
            configurations.add(inputs)
        all_masks.update(masks)
    require(len(all_masks) == 358 and solves == 9984, "incomplete training observations")
    return len(all_masks), solves


def check_controls():
    table = rows("ablation")
    require(
        Counter((r["case"], r["arm"]) for r in table)
        == Counter(itertools.product(cases("main"), ABLATIONS)),
        "incomplete ablation",
    )
    totals = Counter()
    work = {}
    for r in table:
        it = [int(r["it_" + p]) for p in ("y", "x")]
        require(
            min(it) > 0 and all(0 <= float(r["true_" + p]) <= 1.0e-5 for p in ("y", "x")),
            "failed ablation",
        )
        totals[r["arm"]] += sum(it)
        work[r["case"], r["arm"]] = sum(it)
    table = rows("fields")
    pairs = Counter((k, c) for k in ("main", "high") for c in cases(k))
    require(Counter((r["panel"], r["case"]) for r in table) == pairs, "incomplete field checks")
    maxima = defaultdict(Counter)
    for r in table:
        for key, value in r.items():
            if key in ("case", "panel"):
                continue
            x = float(value)
            require(x >= 0 and math.isfinite(x), "non-finite field result")
            if key.endswith("_true"):
                require(
                    x <= (1.0e-9 if key.startswith("strict_") else 1.0e-5),
                    "true residual too large",
                )
            if key.endswith("_it"):
                require(int(value) > 0, "no solve performed")
            maxima[r["panel"]][key] = max(x, maxima[r["panel"]][key])
        require(float(r["operator"]) < 1.0e-11, "native application differs from reference")
        for key in ("it", "true", "E", "Qext"):
            require(
                r["stock_" + key] == r["npw_" + key] == r["zero_" + key],
                "analytical path changed by zero correction",
            )
        if r["panel"] == "main":
            for key, arm in (("npw", "npw"), ("learned", "full")):
                require(work[r["case"], arm] == int(r[key + "_it"]), "inconsistent control counts")
    return dict(totals), {k: dict(v) for k, v in maxima.items()}


def cold():
    trials = rows("cold")
    fingerprints = {q["case"]: q["bf16"] for q in rows("blocks") if q["panel"] == "main"}
    for r in trials:
        if r["selected"] == "neural":
            require(r["sha256"] == fingerprints[r["case"]], "cold export and reference differ")
    return cold_stats(trials, list(cases("main").values()))


def repeatability():
    """Compare fixed-plan counts and residuals with the independent component run."""
    columns = ("it_y", "it_x", "true_y", "true_x")
    mapping = {"npw": "npw", "previous": "unet", "neural": "full"}
    expected = {(r["case"], r["arm"]): r for r in rows("ablation")}
    for r in rows("fixed"):
        ref = expected[r["case"], mapping[r["arm"]]]
        require(all(r[k] == ref[k] for k in columns), "fixed-plan result changed")
    counts = defaultdict(set)
    for r in rows("main"):
        counts[r["case"], r["arm"]].add((r["it_y"], r["it_x"]))
    return {a: sum(len(counts[c, a]) > 1 for c in cases("main")) for a in THREE}


def bootstrap(result, samples=10000, seed=271828):
    """Sensitivity to the sampled masks. Not an error bar for hardware variability."""
    rng = np.random.default_rng(seed)
    speeds = np.log([r["speed"] for r in result["cases"]])
    draws = rng.choice(speeds, size=(samples, len(speeds)), replace=True)
    return np.exp(np.quantile(draws.mean(1), [0.025, 0.975]))


def report():
    check_files()
    metadata()
    main, high = check_cases()
    dev, scores = selection()
    require(dev.isdisjoint(main | high), "validation overlaps held-out particles")
    masks, solves = check_training(main | high | dev)
    print(f"Verified {solves:,} training measurements on {masks} distinct masks")
    print(f"Development score {scores['round2']['score']:.6f} on {len(dev)} distinct masks")
    totals, maxima = check_controls()
    print(
        "Series         Cases   Wins   Iterations NPW / new     Seconds NPW / new   Geo mean   Sum ratio"
    )
    for key in SERIES:
        value = panel(key)
        print(
            f"{key:14s} {value['count']:4d}   {value['speed_wins']:4d} "
            f" {value['base_it']:10.1f} / {value['new_it']:8.1f} "
            f" {value['base_s']:10.3f} / {value['new_s']:8.3f}"
            f"   {value['speed_geomean']:7.4f}    {value['speed_sums']:7.4f}"
        )
    for label in ("prism15", "prism30", "scaling"):
        delta = matched(rows(label))
        peak = max(delta.values())
        where = ", ".join(
            f"{c} {pol.upper()} repeat {j + 1}" for (c, j, pol), gap in delta.items() if gap == peak
        )
        print(
            f"{label}   {len(delta)} relative Qext differences   "
            f"median {statistics.median(delta.values()):.6g}   max {peak:.6g}   {where}"
        )
    old = aggregate(rows("main"), reference="previous")
    print(
        f"Compared with the uncalibrated U-Net, {old['speed_wins']}/17 wins, "
        f"{old['base_s']:.3f} / {old['new_s']:.3f} s"
    )
    low, high = bootstrap(panel("main"))
    print(f"Main panel, bootstrap across complete cases, 95% interval {low:.3f} – {high:.3f}")
    print("Fixed-plan control iterations", totals)
    print("Production cases with varying Y/X counts across repeats", repeatability())
    for arm, result in cold().items():
        print(
            f"Cold {arm:<4s}  NPW {result['base_s']:.3f} s / CLI {result['new_s']:.3f} s"
            f"  ratio of sums {result['speed_sums']:.4f}  geometric mean {result['speed_geomean']:.4f}"
            f"  wins {result['speed_wins']}/{result['count']}"
        )
    for name, q in maxima.items():
        print(
            f"{name}   max relative E {q['learned_E']:.6g}   Qext {q['learned_Qext']:.6g}"
            f"   max true residual {q['learned_true']:.6g}"
        )


if __name__ == "__main__":
    report()
