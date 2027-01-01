"""The offline reader and the README use the same verified measurements."""

import json
from dataclasses import asdict

import pytest

from npw.experiment import Options
from tools import explore
from tools import verify_results as verify


def test_prism30_numbers_and_live_reader():
    p = verify.panel("prism30")
    assert (p["count"], p["speed_wins"], p["it_ratio_wins"]) == (36, 18, 26)
    assert p["base_s"] == pytest.approx(779.3217)
    assert p["new_s"] == pytest.approx(568.573747)
    cells = explore.grid(30)["cells"]
    assert {c["case"] for c in cells} == set(verify.cases("prism30"))
    cell = next(x for x in cells if x["n"] == 4 and x["g"] == 36)
    assert cell["size"] == 40320
    assert cell["speed"] == pytest.approx(1.47637218)
    assert cell["new_it"] == 5788.5
    assert len(cell["trials"]) == 4


def test_prism15_under_load_and_complete_offline_reader(tmp_path):
    p = verify.panel("prism15")
    assert (p["count"], p["speed_wins"], p["it_ratio_wins"]) == (36, 31, 36)
    assert p["base_s"] == pytest.approx(1260.1201)
    assert p["new_s"] == pytest.approx(773.7639)
    q = max(p["cases"], key=lambda x: x["speed"])
    assert (q["base_it"], q["new_it"]) == (11178, 6184)
    output = tmp_path / "heatmap.html"
    explore.write(output, "en")
    page = output.read_text()
    data = json.loads(page.split("const grids = ", 1)[1].split(";\n", 1)[0])
    assert set(data) == {"15", "30"}
    for d, group in data.items():
        assert len(group["cells"]) == 36 and not group["local"]
        assert all(len(c["trials"]) == 4 for c in group["cells"])
        assert group["cells"] == explore.grid(int(d))["cells"]
    assert "large" not in data["15"]
    large = data["30"]["large"]
    assert sorted(c["g"] for c in large) == [40, 48, 64, 72, 96, 128]
    assert all(c["n"] == 3 and len(c["trials"]) == 4 for c in large)
    last = max(large, key=lambda cell: cell["g"])
    assert last["size"] == 1816064
    assert last["speed"] == pytest.approx(1.308704148)
    assert last["delta_qext"] == pytest.approx(1.31659740928e-5, abs=1.0e-14)


def test_local_larger_prisms_keep_their_own_measurements(tmp_path):
    cfg = dict(
        inputs=[asdict(c) for c in verify.cases("scaling").values()],
        repeats=2,
        options=asdict(Options(fixed=True)),
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    data = (verify.DATA / "scaling.csv").read_text()
    table = tmp_path / "trials.csv"
    table.write_text(data)
    output = tmp_path / "ru.html"
    explore.write(output, "ru", tmp_path)
    page = output.read_text()
    panels = json.loads(page.split("const grids = ", 1)[1].split(";\n", 1)[0])
    assert set(panels) == {"30"}
    panel = panels["30"]
    assert panel["local"] and panel["cells"] == [] and panel["flags"] == " --fixed"
    assert panel["large"] == explore.grid(30, large=True)["cells"]
    with pytest.raises(ValueError, match="use DPL 30"):
        explore.grid(15, large=True)
    table.write_text("\n".join(data.splitlines()[:-1]))
    with pytest.raises(ValueError, match="missing"):
        explore.write(output, "ru", tmp_path)
    assert output.read_text() == page
    cfg["inputs"][0]["n"] = 4
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="6 prism cases in scaling"):
        explore.write(output, "ru", tmp_path)


def test_local_readout_and_missing_run(tmp_path):
    cfg = dict(
        inputs=[asdict(c) for c in verify.cases("prism30").values()],
        repeats=2,
        options=asdict(Options()),
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    data = (verify.DATA / "prism30.csv").read_text()
    table = tmp_path / "trials.csv"
    table.write_text(data)
    html = tmp_path / "local.html"
    explore.write(html, "ru", tmp_path)
    page = html.read_text()
    assert '<html lang="ru">' in page
    assert "__GRIDS__" not in page and "https://" not in page
    assert '"local":true' in page
    cells = explore.grid(30, tmp_path)["cells"]
    assert cells == explore.grid(30)["cells"]
    cfg["options"] = asdict(
        Options(fast=True, layout="cpu_bf16", high_index=True, limit=8000, timeout=900.0)
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert (
        explore.grid(30, tmp_path)["flags"]
        == " --fast --high-index --bf16 --limit 8000 --timeout 900.0"
    )
    cfg["repeats"] = 10**12
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="missing"):
        explore.grid(30, tmp_path)
    cfg["repeats"] = 2
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    table.write_text("\n".join(data.splitlines()[:-1]))
    with pytest.raises(ValueError, match="missing"):
        explore.write(html, "ru", tmp_path)
    assert html.read_text() == page
    cfg["inputs"][0]["grid"] = 17
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="36 prism cases"):
        explore.grid(30, tmp_path)


def test_native_scaling_includes_export_and_both_polarizations():
    from tools.extinction import differences

    cases = verify.cases("scaling")
    r = verify.panel("scaling")
    measurements = {cases[v["case"]].grid: v for v in r["cases"]}
    assert set(measurements) == {40, 48, 64, 72, 96, 128} and r["speed_wins"] == 6
    for v in measurements.values():
        assert 0 < v["prep_s"] < v["new_s"] < v["base_s"]
        assert v["repeats"] == 2 and v["max_true"] <= 1e-5
    assert measurements[64]["speed"] == pytest.approx(1.27003447)
    assert (measurements[72]["base_it"], measurements[72]["new_it"]) == (2330, 1793)
    assert measurements[72]["prep_s"] == pytest.approx(1.7090226245)
    assert measurements[72]["speed"] == pytest.approx(1.24561855)
    large = measurements[96]
    assert (large["base_it"], large["new_it"]) == (4040.5, 2854)
    assert large["base_s"] == pytest.approx(3065.17375)
    assert large["prep_s"] == pytest.approx(3.894194767)
    assert large["new_s"] == pytest.approx(2063.07554477)
    assert large["speed"] == pytest.approx(1.485730252)
    delta = differences(verify.rows("scaling"))
    assert set(delta) == set(cases)
    assert delta[large["case"]] == pytest.approx(6.45553900457e-6, abs=1.0e-14)
    assert delta[measurements[64]["case"]] == pytest.approx(1.24758542695e-5, abs=1.0e-14)
    assert delta[measurements[128]["case"]] == max(delta.values())
    assert max(delta.values()) == pytest.approx(1.31659740928e-5, abs=1.0e-14)


def test_largest_native_case_uses_both_complete_pairs():
    cases = verify.cases("scaling")
    (key,) = [c.key for c in cases.values() if c.grid == 128]
    assert cases[key] == verify.cases("large")[key]
    trials = [v for v in verify.rows("scaling") if v["case"] == key]
    assert [(int(v["repeat"]), int(v["order"]), v["arm"]) for v in trials] == [
        (0, 0, "npw"),
        (0, 1, "neural"),
        (1, 0, "neural"),
        (1, 1, "npw"),
    ]
    assert [(int(v["it_y"]), int(v["it_x"])) for v in trials] == [
        (4258, 3340),
        (3044, 2365),
        (3086, 2373),
        (4131, 3339),
    ]

    def total(row):
        return float(row["wall_s"]) + float(row["prep_s"])

    a, b, c, d = trials
    assert total(a) / total(b) == pytest.approx(1.274256065)
    assert total(d) / total(c) == pytest.approx(1.343981435)
    (point,) = [v for v in verify.panel("scaling")["cases"] if v["case"] == key]
    assert (point["base_it"], point["new_it"]) == (7534, 5434)
    assert point["base_s"] == pytest.approx(14133.1664)
    assert point["new_s"] == pytest.approx(10799.359370412)
    assert point["prep_s"] == pytest.approx(9.242870412)
    assert point["speed"] == pytest.approx(1.308704148)
    assert point["max_true"] == pytest.approx(9.8554167559e-6, abs=1.0e-14)


def test_extinction_compares_each_repeat_and_polarization():
    from tools.extinction import differences

    sample = [
        dict(case="a", arm=arm, repeat=j, qext_y=y, qext_x=x)
        for j, arm, y, x in (
            (0, "npw", 4, 2),
            (0, "neural", 4, 2),
            (1, "neural", 8, 3.75),
            (1, "npw", 8, 4),
        )
    ]
    assert differences(sample) == {"a": 0.0625}
    with pytest.raises(ValueError, match="duplicate"):
        differences(sample + [sample[0]])
    with pytest.raises(ValueError, match="incomplete"):
        differences(sample[:-1])
    for value in (0, -1, "nan", "inf", "", None):
        with pytest.raises(ValueError, match="Qext|qext_x"):
            differences([dict(sample[0], qext_x=value), *sample[1:]])


def test_published_extinction_uses_all_576_values():
    from statistics import median

    from tools.extinction import differences, matched

    for d, key, peak, mid, pol in (
        (15, "prism_6_1_g36_n3.5_d15_r1", 1.1619082268722437e-5, 2.305322983485748e-6, "x"),
        (30, "prism_6_1_g32_n3_d30_r1", 5.880447275438786e-6, 6.006436777396093e-7, "y"),
    ):
        raw = verify.rows(f"prism{d}")
        pairs = matched(raw)
        assert len(pairs) == 144
        largest = max(pairs.values())
        winners = {k for k, v in pairs.items() if v == largest}
        assert winners == {(key, j, pol) for j in ([1] if d == 15 else [0, 1])}
        assert median(pairs.values()) == pytest.approx(mid, abs=1.0e-14)
        gaps = differences(raw)
        assert len(gaps) == 36 and max(gaps, key=gaps.get) == key
        assert gaps[key] == pytest.approx(peak, abs=1.0e-14)
        cells = explore.grid(d)["cells"]
        assert {x["case"]: x["delta_qext"] for x in cells} == gaps
        assert all(len(trial) == 11 for cell in cells for trial in cell["trials"])


@pytest.mark.native
def test_offline_grid_reads_real_cross_sections(monkeypatch, prism, tmp_path):
    from npw.experiment import benchmark

    folder = tmp_path / "particle"
    c = prism.case
    benchmark(folder, [c], Options())
    monkeypatch.setattr(explore, "cases", lambda _: {c.key: c})
    (cell,) = explore.grid(30, folder)["cells"]
    assert cell["delta_qext"] < 1e-4
    first = cell["trials"][0]
    assert first[:3] == [1, 1, "npw"]
    source = folder / c.key / "repeat_0/npw/out/CrossSec-Y"
    assert first[9] == float(source.read_text().split("Qext")[1].split("=")[1].split()[0])
    source.write_text("Qext = 3\nQext = 4\n")
    with pytest.raises(ValueError, match="duplicate Qext"):
        explore.grid(30, folder)
    source.unlink()
    with pytest.raises(FileNotFoundError):
        explore.grid(30, folder)


def test_legacy_time_only_csv_stays_readable(tmp_path):
    cfg = dict(
        inputs=[asdict(c) for c in verify.cases("prism15").values()],
        repeats=2,
        options=asdict(Options()),
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    data = (verify.DATA / "prism15.csv").read_text().splitlines()
    (tmp_path / "trials.csv").write_text("\n".join(line.rsplit(",", 2)[0] for line in data))
    cells = explore.grid(15, tmp_path)["cells"]
    assert all(c["delta_qext"] is None for c in cells)
    assert all(len(r) == 9 for c in cells for r in c["trials"])
