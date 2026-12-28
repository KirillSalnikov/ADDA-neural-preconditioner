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
    cases = verify.cases("scaling")
    r = verify.panel("scaling")
    measurements = {cases[v["case"]].grid: v for v in r["cases"]}
    assert set(measurements) == {40, 48, 64, 72} and r["speed_wins"] == 4
    for v in measurements.values():
        assert 0 < v["prep_s"] < v["new_s"] < v["base_s"]
        assert v["repeats"] == 2 and v["max_true"] <= 1e-5
    assert measurements[64]["speed"] == pytest.approx(1.27003447)
    last = measurements[72]
    assert (last["base_it"], last["new_it"]) == (2330, 1793)
    assert last["prep_s"] == pytest.approx(1.7090226245)
    assert last["speed"] == pytest.approx(1.24561855)
