"""Build a self-contained, offline reader for the measured prism grids."""

import argparse
import csv
import json
import math
from pathlib import Path

from npw.case import Case
from npw.experiment import Options
from npw.geometry import adda_positions

from . import extinction
from .verify_results import PAIR, cases, check_files, check_pairs, require, rows


def grid(dpl, run=None):
    """Only show a cell after checking the complete AB/BA set, with both polarizations."""
    name = f"prism{dpl}"
    spec = cases(name)
    flags = ""
    if run is None:
        repeats = 2
        data = rows(name)
    else:
        config = json.loads((run / "config.json").read_text())
        inputs = [Case(**x) for x in config["inputs"]]
        require(
            len(inputs) == len(spec) and set(inputs) == set(spec.values()),
            f"expected exactly the 36 prism cases at DPL {dpl}",
        )
        opt = Options(**config["options"])
        require(
            opt.layout in ("original", "cpu_bf16")
            and opt.device in ("cpu", "cuda")
            and not (opt.device == "cuda" and (opt.fast or opt.layout == "cpu_bf16")),
            "unknown benchmark backend",
        )
        require(type(opt.limit) is int and opt.limit > 0, "invalid iteration limit")
        require(math.isfinite(opt.timeout) and opt.timeout > 0, "invalid timeout")
        for on, flag in (
            (opt.fixed, "--fixed"),
            (opt.fields, "--fields"),
            (opt.fast, "--fast"),
            (opt.high_index, "--high-index"),
            (opt.layout == "cpu_bf16", "--bf16"),
            (opt.device == "cuda", "--device cuda"),
        ):
            if on:
                flags += " " + flag
        if opt.limit != Options.limit:
            flags += f" --limit {opt.limit}"
        if opt.timeout != Options.timeout:
            flags += f" --timeout {opt.timeout}"
        repeats = config["repeats"]
        with (run / "trials.csv").open(newline="", encoding="utf-8") as file:
            data = list(csv.DictReader(file))
    report = check_pairs(data, spec, repeats, PAIR)
    if run is not None and (run / "summary.json").is_file():
        extinction.attach(data, run)
    # A standalone timing CSV from an older local run may lack cross sections.
    has_q = run is None or any(k in data[0] for k in ("qext_y", "qext_x"))
    delta = extinction.differences(data) if has_q else {}
    cells = []
    for value in report["cases"]:
        key = value["case"]
        c = spec[key]
        trials = []
        for r in data:
            if r["case"] != key:
                continue
            trials.append(
                [
                    int(r["repeat"]) + 1,
                    int(r["order"]) + 1,
                    r["arm"],
                    float(r["wall_s"]),
                    float(r["prep_s"]),
                    int(r["it_y"]),
                    int(r["it_x"]),
                    float(r["true_y"]),
                    float(r["true_x"]),
                    *([float(r["qext_y"]), float(r["qext_x"])] if has_q else []),
                ]
            )
        cells.append(
            dict(
                **value,
                g=c.grid,
                n=c.n,
                size=len(adda_positions(c.shape, c.params, c.grid)[0]),
                delta_qext=delta.get(key),
                trials=sorted(trials),
            )
        )
    return dict(cells=cells, flags=flags, local=run is not None, repeats=repeats)


def write(out, lang, run=None):
    require(lang in ("en", "ru"), "choose English or Russian")
    check_files()
    if run is None:
        grids = {d: grid(d) for d in (30, 15)}
    else:
        inputs = json.loads((run / "config.json").read_text())["inputs"]
        require(isinstance(inputs, list) and inputs, "missing benchmark cases")
        dpl = inputs[0]["dpl"]
        require(dpl in (15, 30), "the prism grids use DPL 15 or 30")
        grids = {int(dpl): grid(int(dpl), run)}
    data = json.dumps(grids, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("heatmap.html").read_text()
    page = template.replace("__LANG__", lang).replace("__GRIDS__", data.replace("<", "\\u003c"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("run/heatmap.html"))
    parser.add_argument("--lang", choices=["ru", "en"], default="en")
    parser.add_argument("--from-run", type=Path, help="directory of a completed prism benchmark")
    opt = parser.parse_args()
    if opt.out.suffix.lower() != ".html":
        parser.error("output must be an HTML file")
    try:
        write(opt.out, opt.lang, opt.from_run)
    except (OSError, ValueError, TypeError, KeyError) as err:
        parser.error(str(err))
    print(opt.out.resolve().as_uri())


if __name__ == "__main__":
    main()
