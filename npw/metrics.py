"""Compute comparable iteration and time ratios from two-polarization trials."""

import itertools
import math
import statistics
from collections import Counter, defaultdict


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def validate(record, *, elapsed=False):
    times = [float(record[k]) for k in ("wall_s", "prep_s")]
    it = [int(record[k]) for k in ("it_y", "it_x")]
    res = [float(record[k]) for k in ("true_y", "true_x")]
    if (
        not all(math.isfinite(x) for x in times)
        or times[0] <= 0
        or times[1] < 0
        or (times[1] == 0) != (elapsed or record["arm"] == "npw")
        or not all(0 <= x <= 1.0e-5 for x in res)
        or min(it) < 1
    ):
        raise ValueError(f"unverified time, iteration count or true residual in {record['case']}")


def aggregate(records, candidate="neural", reference="npw", *, elapsed=False):
    """Never drop an incomplete pair. One geometric-mean vote per case."""
    if not records or candidate == reference:
        raise ValueError("two different arms and at least one case are required")
    sets = defaultdict(list)
    for r in records:
        validate(r, elapsed=elapsed)
        sets[r["case"]].append(r)
    cases = []
    for key, measurements in sets.items():
        by_arm = defaultdict(dict)
        for q in measurements:
            arm = q["arm"]
            rep = int(q["repeat"])
            if rep in by_arm[arm]:
                raise ValueError(f"duplicate record {key}, arm {arm}, repeat {rep}")
            by_arm[arm][rep] = q
        x = by_arm[reference]
        y = by_arm[candidate]
        if not x or set(x) != set(y) or sorted(x) != list(range(len(x))):
            raise ValueError(f"incomplete pair {key}")

        def med(arm, *cols):
            return statistics.median(sum(float(r[t]) for t in cols) for r in arm.values())

        a, b = med(x, "wall_s", "prep_s"), med(y, "wall_s", "prep_s")
        i, j = med(x, "it_y", "it_x"), med(y, "it_y", "it_x")
        cases.append(
            dict(
                case=key,
                repeats=len(x),
                base_s=a,
                new_s=b,
                prep_s=med(y, "prep_s"),
                speed=a / b,
                base_it=i,
                new_it=j,
                it_ratio=i / j,
                max_true=max(
                    float(r[col])
                    for arm in (x, y)
                    for r in arm.values()
                    for col in ("true_x", "true_y")
                ),
            )
        )
    out = dict(reference=reference, candidate=candidate, count=len(cases), cases=cases)
    for name in ("base_s", "new_s", "base_it", "new_it", "prep_s"):
        out[name] = sum(c[name] for c in cases)
    for name in ("speed", "it_ratio"):
        out[name + "_geomean"] = statistics.geometric_mean(c[name] for c in cases)
        out[name + "_wins"] = sum(c[name] > 1 for c in cases)
        out[name + "_ties"] = sum(c[name] == 1 for c in cases)
    out.update(
        speed_sums=out["base_s"] / out["new_s"],
        it_ratio_sums=out["base_it"] / out["new_it"],
        max_true=max(c["max_true"] for c in cases),
    )
    return out


def check_pairs(trials, expected, repeats, arms, *, candidate="neural", elapsed=False):
    """Missing cases, order imbalance and duplicated slots invalidate an entire series."""
    require(len(arms) >= 2 and len(set(arms)) == len(arms), "a pair needs distinct arms")
    require(
        type(repeats) is int and repeats > 0 and repeats % len(arms) == 0, "unbalanced protocol"
    )
    expected = list(expected)
    require(expected and len(set(expected)) == len(expected), "empty or duplicate case list")
    # Validate cardinality before expanding a repeat count read from a run file.
    require(len(trials) == len(expected) * repeats * len(arms), "missing or duplicated trial")
    expected = set(expected)
    target = Counter(itertools.product(expected, range(repeats), arms))
    records = Counter((r["case"], int(r["repeat"]), r["arm"]) for r in trials)
    require(records == target, "missing or duplicated case, arm or repeat")
    slots = Counter((r["case"], int(r["repeat"]), int(r["order"])) for r in trials)
    require(
        slots == Counter(itertools.product(expected, range(repeats), range(len(arms)))),
        "incomplete sequence of solves",
    )
    counts = Counter((r["case"], r["arm"], int(r["order"])) for r in trials)
    require(
        all(
            counts[k] == repeats // len(arms)
            for k in itertools.product(expected, arms, range(len(arms)))
        ),
        "within-case order is not balanced",
    )
    return aggregate(trials, candidate=candidate, elapsed=elapsed)


def measurement(c, repeat, slot, name, row, prep):
    if not row["ok"] or row["eps"] != 5 or row["blocks"] != (name != "npw"):
        raise ValueError("a failed solve has no speedup")
    a, b = row["counts"]
    if a + b != row["it"]:
        raise ValueError("per-polarization work does not add up")
    y, x = row["true"]
    record = dict(
        case=c.key,
        repeat=repeat,
        order=slot,
        arm=name,
        it_y=a,
        it_x=b,
        true_y=y,
        true_x=x,
        wall_s=row["wall_adda"],
        prep_s=0.0 if name == "npw" else prep["export_s"],
    )
    validate(record)
    return record
