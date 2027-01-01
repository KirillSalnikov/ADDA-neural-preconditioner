"""Catch broken offline documentation and stale figure references in clean checkouts."""

import re
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import pytest

from npw.case import ROOT


def test_manual_links_and_figures():
    manuals = [ROOT / "README.md"]
    for folder in ("docs", "results", "training", "vendor"):
        manuals.extend((ROOT / folder).glob("*.md"))
    images = set()
    for doc in manuals:
        content = doc.read_text(encoding="utf-8")
        assert content.count(chr(96) * 3) % 2 == 0
        for href in re.findall(r"\[[^\]\n]*\]\(([^)\n]+)\)", content):
            if href.startswith("https://"):
                continue
            path, _, anchor = href.partition("#")
            file = (doc.parent / path).resolve() if path else doc
            assert file.is_relative_to(ROOT) and file.exists(), (doc, href)
            if anchor:
                text = file.read_text(encoding="utf-8")
                assert f"## {anchor.replace('-', ' ')}\n" in text.lower()
            if file.suffix in (".svg", ".png"):
                images.add(file)
    expected = ROOT / "docs/assets"
    assert images == {
        expected / name
        for name in (
            "cover.png",
            "architecture.svg",
            "components.svg",
            "cases.svg",
            "prism15.svg",
            "prism30.svg",
            "scaling.svg",
        )
    }
    for path in images:
        assert path.stat().st_size < 1_000_000
        if path.suffix == ".png":
            assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            continue
        vector = ElementTree.parse(path).getroot()
        assert vector.tag.endswith("}svg") and "viewBox" in vector.attrib
        for item in vector.iter():
            assert not item.tag.endswith("}script")
            for key, target in item.attrib.items():
                if key.endswith("href"):
                    assert target.startswith(("#", "data:image/png;base64,")), target


def test_published_speed_is_derived_from_trials():
    from tools.verify_results import panel

    p = panel("main")
    md = Path(ROOT / "README.md").read_text(encoding="utf-8")
    assert f"{100 * (1 - 1 / p['speed_sums']):.1f}% less total time" in md
    for field in ("base_s", "new_s"):
        assert f"{p[field]:.2f} s" in md
    for field in ("base_it", "new_it"):
        assert f"{p[field]:,.0f}" in md
    for field in ("speed_sums", "speed_geomean"):
        assert f"{p[field]:.3f}×" in md


@pytest.mark.slow
def test_regenerate_all_figures_and_check_heatmap_numbers(tmp_path):
    from tools import figures
    from tools import verify_results as verify

    out = tmp_path / "assets"
    pdf = tmp_path / "new" / "plots.pdf"
    figures.render(out, pdf)
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF-")
    assert len(re.findall(rb"/Type\s*/Page\b", data)) == 6
    assert {q.name for q in out.iterdir()} == {q.name for q in (ROOT / "docs/assets").iterdir()}
    for dpl in (15, 30):
        measured = verify.panel(f"prism{dpl}")["cases"]
        expected = Counter(f"{p[key]:.2f}" for p in measured for key in ("speed", "it_ratio"))
        f = figures.heatmap(dpl)
        try:
            texts = (t.get_text() for t in f.axes[0].texts)
            assert Counter(t for t in texts if re.fullmatch(r"\d+\.\d\d", t)) == expected
        finally:
            figures.plt.close(f)

    f = figures.scaling()
    try:
        # Check the displayed rows, including setup, against both source panels.
        rows = {}
        for label in f.axes[0].texts:
            x, y = label.get_position()
            if x > 620 and y > 160:
                rows.setdefault(y, []).append((x, label.get_text()))
        displayed = [[s for _, s in sorted(row)] for _, row in sorted(rows.items())]
        expected = []
        for name in ("prism30", "scaling"):
            cases = verify.cases(name)
            for record in verify.panel(name)["cases"]:
                case = cases[record["case"]]
                if case.n == 3:
                    expected.append(
                        [
                            str(case.grid),
                            f"{record['base_s']:.3f}",
                            f"{record['new_s']:.3f}",
                            f"{record['prep_s']:.3f}",
                            f"{record['speed']:.2f}×",
                        ]
                    )
        assert displayed == sorted(expected, key=lambda row: int(row[0]))
    finally:
        figures.plt.close(f)


def test_fixed_build_preserves_original_sources_and_ignores_binaries(tmp_path, monkeypatch):
    from tools import build_fixed

    src = tmp_path / "vendor/adda/src"
    fixed = tmp_path / "build/fixed/src"
    src.mkdir(parents=True)
    (src / "fft.c").write_text("FFTW_MEASURE\n")
    (src / "x.o").write_bytes(b"object")
    (src / "githash.h").write_text("temporary")
    monkeypatch.setattr(build_fixed, "__file__", str(tmp_path / "tools/build_fixed.py"))
    build_fixed.main()
    assert (src / "fft.c").read_text() == "FFTW_MEASURE\n"
    assert (fixed / "fft.c").read_text() == "FFTW_ESTIMATE\n"
    assert sorted(p.name for p in fixed.iterdir()) == ["fft.c"]
    (src / "fft.c").write_text("different upstream source\n")
    with pytest.raises(RuntimeError, match="planning settings"):
        build_fixed.main()
