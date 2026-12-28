import itertools
from collections import Counter

import pytest

from npw.case import choose
from npw.experiment import benchmark, load_cases
from npw.metrics import aggregate, measurement
from tools import verify_results as verify


def test_published_speedups():
    verify.check_files()
    r = verify.panel("main")
    assert r["count"] == 17
    assert (r["base_it"], r["new_it"]) == (14073, 10499)
    assert r["it_ratio_wins"] == 16 and r["it_ratio_ties"] == 1
    assert r["base_s"] == pytest.approx(140.6366)
    assert r["new_s"] == pytest.approx(111.051446)
    assert r["prep_s"] == pytest.approx(1.03596, abs=1.0e-5)
    assert r["speed_geomean"] == pytest.approx(1.16347, abs=1.0e-5)
    assert r["speed_sums"] == pytest.approx(1.2664, abs=1.0e-4)
    assert r["max_true"] <= 1.0e-5 and r["speed_wins"] == 13
    inputs = verify.cases("main")
    losses = [inputs[x["case"]].n for x in r["cases"] if x["speed"] <= 1.0]
    assert sorted(losses) == [1.5, 1.5, 2.0, 2.0]
    assert sum(c.n >= 3 for c in inputs.values()) == 11
    old = aggregate(verify.rows("main"), reference="previous")
    assert old["base_s"] == pytest.approx(126.885694) and old["speed_wins"] == 15


def test_every_reported_timing_is_balanced_and_complete():
    for label in verify.SERIES:
        r = verify.panel(label)
        assert r["max_true"] <= 1.0e-5
        assert r["count"] > 0
    assert verify.panel("high")["speed_wins"] == 15
    assert verify.panel("bf16")["speed_wins"] == 14
    assert verify.panel("high_default")["speed_sums"] == pytest.approx(1.21566, abs=1.0e-5)
    pinned = verify.panel("pinned")
    assert pinned["speed_wins"] == 13 and pinned["speed_sums"] == pytest.approx(1.24711142)
    assert (pinned["base_it"], pinned["new_it"]) == (14056, 10486)
    rerun = verify.panel("release")
    assert rerun["speed_wins"] == 13
    assert rerun["speed_geomean"] == pytest.approx(1.1598723)
    assert rerun["speed_sums"] == pytest.approx(1.2705340)
    assert (rerun["base_it"], rerun["new_it"]) == (14078, 10510.5)


def test_control_totals_and_independent_masks():
    main, high = verify.check_cases()
    assert len(main | high) == 25
    totals, maxima = verify.check_controls()
    assert totals == dict(
        npw=13956,
        unet=11856,
        unet_calibration=10726,
        unet_surface=11627,
        full=10476,
        without_maps=13274,
        D_only=11754,
        S_only=13973,
    )
    assert maxima["main"]["learned_E"] < 2.25e-5
    assert maxima["high"]["learned_Qext"] < 1.8e-5


def test_training_split_does_not_overlap_even_after_rotation():
    main, high = verify.check_cases()
    reserved = main | high | verify.selection()[0]
    assert verify.check_training(reserved) == (358, 9984)
    sample = verify.mask_id(verify.particles(1)[0])
    with pytest.raises(ValueError, match="training mask"):
        verify.check_training(reserved | {sample})


def test_fixed_plan_repeats_match_component_controls():
    assert verify.repeatability() == {"npw": 9, "previous": 8, "neural": 9}
    fixed = verify.panel("fixed")
    assert (fixed["base_it"], fixed["new_it"]) == (13956, 10476)
    assert fixed["max_true"] <= 1e-5


def test_published_process_times_include_startup():
    results = verify.cold()
    assert results["auto"]["base_s"] == pytest.approx(148.8861314)
    assert results["auto"]["new_s"] == pytest.approx(132.619353)
    assert results["fast"]["new_s"] == pytest.approx(121.2484219)
    assert results["fast"]["speed_wins"] == 11 and results["auto"]["speed_wins"] == 8
    assert results["auto"]["speed_geomean"] < 1 < results["fast"]["speed_geomean"]
    assert sum(r["selected"] == "neural" for r in verify.rows("cold")) == 84
    assert max(r["max_true"] for r in results.values()) <= 1e-5


def test_router_is_not_used_for_headline():
    inputs = verify.cases("main")
    assert Counter(choose(c)["arm"] for c in inputs.values()) == {"neural": 14, "analytical": 3}
    assert len([r for r in verify.rows("main") if r["arm"] == "neural"]) == 17 * 3


def test_median_of_paired_total_includes_setup():
    trials = []
    for arm, j in itertools.product(("npw", "neural"), range(3)):
        raw = [7.0, 2.0, 3.0][j] if arm == "neural" else 10.0
        prep = [0.5, 6.0, 1.0][j] if arm == "neural" else 0.0
        trials.append(
            dict(
                case="a",
                arm=arm,
                repeat=j,
                wall_s=raw,
                prep_s=prep,
                it_y=10,
                it_x=5,
                true_y=1.0e-5,
                true_x=1.0e-7,
            )
        )
    r = aggregate(trials)
    assert r["new_s"] == 7.5 and r["speed_sums"] == pytest.approx(10 / 7.5)
    assert r["it_ratio_ties"] == 1 and r["speed_wins"] == 1


@pytest.mark.parametrize(
    "change",
    [
        dict(wall_s=0),
        dict(prep_s=-1),
        dict(true_x="NaN"),
        dict(true_y=1.1e-5),
        dict(it_x=0),
        dict(it_y="2.4"),
        dict(arm="unknown"),
        dict(repeat=12),
        dict(order=9),
        dict(case="missing"),
    ],
)
def test_bad_public_measurement_fails_closed(change):
    rows = verify.rows("main")
    rows[0].update(change)
    with pytest.raises(ValueError):
        verify.check_pairs(rows, verify.cases("main"), 3, verify.THREE)


def test_reject_dropped_or_duplicated_run():
    rows = verify.rows("main")
    with pytest.raises(ValueError, match="incomplete"):
        aggregate(rows[1:])
    with pytest.raises(ValueError, match="duplicate"):
        aggregate(rows + [rows[0]])
    with pytest.raises(ValueError):
        verify.check_pairs(rows[9:], verify.cases("main"), 3, verify.THREE)


def test_invalid_cases_and_repeats(tmp_path, prism, example):
    raw = example.read_text().strip()[1:-1]
    copy = tmp_path / "repeated.json"
    copy.write_text(f"[{raw},{raw}]")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(copy)
    with pytest.raises(ValueError, match="even"):
        benchmark(tmp_path / "ignored", [prism.case], None, repeats=3)
    with pytest.raises(ValueError, match="failed"):
        measurement(prism.case, 0, 0, "npw", {"ok": False}, None)


def test_selection_uses_balanced_geometric_score():
    dev, scores = verify.selection()
    main, high = verify.check_cases()
    assert dev.isdisjoint(main | high)
    assert scores["round2"]["wins"] == 32
    assert scores["round2"]["score"] == pytest.approx(1.2961089646683148)
    assert scores["round2"]["total"] == 24096 > scores["runner_up"]["total"]
    assert scores["round2"]["score"] > scores["runner_up"]["score"]


def test_cold_time_comparison_counts_startup_once():
    from tools.cold import stats

    c = next(c for c in verify.cases("main").values() if choose(c, "cpu_bf16")["arm"] == "neural")
    trials = []
    for rep, i in itertools.product(range(3), range(3)):
        arm = ("npw", "auto", "fast")[i]
        trials.append(
            dict(
                case=c.key,
                arm=arm,
                selected=("npw" if i == 0 else "neural"),
                repeat=rep,
                order=(rep + i) % 3,
                elapsed_s=(10.0, 11.0, 8.0)[i],
                adda_s=7.0,
                it_y=100,
                it_x=101,
                true_y=1.0e-6,
                true_x=1.0e-6,
                sha256="a" * 64 if i else "",
            )
        )
    value = stats(trials, [c])
    assert value["fast"]["speed_sums"] == 1.25
    assert value["auto"]["speed_sums"] == pytest.approx(10 / 11)
    trials[-1]["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="disagree"):
        stats(trials, [c])
