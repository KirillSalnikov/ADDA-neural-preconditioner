import itertools
from dataclasses import replace

import numpy as np
import pytest

from npw import Case, features, predict
from npw.case import choose, kernel
from npw.geometry import adda_fft_fit, adda_positions, c_round
from npw.predict import Particle, volumes
from tools.verify_results import mask_id


@pytest.mark.parametrize(
    "shape,params,box,n,batch,nops",
    [
        ("sphere", (), (16, 16, 16), 2176, 1, 48),
        ("box", (0.7, 1.15), (16, 11, 18), 3168, 1, 8),
        ("ellipsoid", (0.8, 1.2), (16, 13, 19), 2068, 1, 8),
        ("cylinder", (0.8,), (16, 16, 13), 2704, 1, 16),
        ("capsule", (0.7,), (16, 16, 27), 4512, 1, 16),
        ("plate", (0.45,), (16, 16, 7), 1184, 1, 16),
        ("prism", (5, 0.92), (16, 17, 15), 2790, 2, 8),
        ("prism", (6, 1), (16, 18, 16), 3520, 2, 16),
        ("bisphere", (1.1,), (16, 16, 34), 4304, 1, 16),
    ],
)
def test_voxel_geometry(shape, params, box, n, batch, nops):
    c = Case(shape, params, 16, 3, 30)
    p = Particle(c, kernel(c))
    assert p.box == box and p.n == n
    x, y, z = p.positions.T
    assert np.all(np.diff(x + box[0] * (y + box[1] * z)) > 0)
    assert all(f >= 2 * b and f % 2 == 0 for b, f in zip(p.box, p.fft_grid, strict=True))
    data, ops, index, dims, condition, depth = volumes(p)
    assert len(ops) == nops and len(data) == batch
    assert data[0].shape[0] == 9 and data[0][0].sum() == n
    assert len(index) == n and np.unique(index).size == n
    assert tuple(np.ptp(p.positions, axis=0) + 1) == dims
    assert condition.shape == (7,) and (depth > 0).all()
    assert all(v.shape[0] == 9 and all(b % 4 == 0 for b in v.shape[1:]) for v in data)


@pytest.mark.parametrize(
    "bad",
    [
        dict(grid=-5),
        dict(grid=10**9),
        dict(grid=1),
        dict(n=np.nan),
        dict(n=1),
        dict(n=0),
        dict(dpl=0),
        dict(dpl=np.inf),
        dict(params=(2, 1)),
        dict(params=(5.5, 1)),
        dict(params=(6, -1)),
        dict(params=(6,)),
        dict(ranks=2),
        dict(shape="glass"),
        dict(shape="plate", params=(1.1,)),
        dict(shape="box", params=(1, 0.001)),
        dict(shape="sphere", params=(1,)),
        dict(params=(True, 1)),
        dict(params=None),
    ],
)
def test_bad_inputs(prism, bad):
    with pytest.raises(ValueError):
        replace(prism.case, **bad)


def test_fft_rounding_and_divisors():
    assert [c_round(x) for x in (-2.5, -1.5, 0.5, 2.5)] == [-3, -2, 1, 3]
    assert [adda_fft_fit(x, 1) for x in (22, 26, 34, 41, 58, 66)] == [22, 26, 36, 42, 60, 66]
    for pair in [(0, 1), (8, 0), (6, 17)]:
        with pytest.raises(ValueError):
            adda_fft_fit(*pair)


def test_material_and_route(prism):
    c = prism.case
    assert kernel(c) == ("hann", 0.15, -0.8)
    for n, d, old, new in [(4, 30, 0.05, 0.075), (4, 15, 0.30, 0.19)]:
        q = replace(c, n=n, dpl=d)
        assert kernel(q)[1] == old and kernel(q, True)[1] == new
        near = replace(q, n=n - 1.0e-6)
        assert kernel(near, True) == kernel(near)
    for x in (replace(c, n=4.5), replace(c, dpl=40), replace(c, grid=14)):
        assert choose(x)["arm"] == "analytical"
    assert choose(Case("plate", (0.45,), 32, 1.5, 30))["arm"] == "analytical"
    assert choose(replace(c, grid=32))["arm"] == "neural"


def test_mask_identity_and_invariance():
    a = Case("box", (0.5, 0.75), 16, 3, 30)
    b = Case("box", (0.75, 0.5), 16, 4, 15)
    assert mask_id(a) == mask_id(b)
    assert mask_id(a) != mask_id(replace(a, params=(0.5, 0.9)))
    sites, _ = adda_positions(a.shape, a.params, a.grid)
    basis = features.coefficients(sites)
    assert np.array_equal(basis, features.coefficients(sites[::-1] + [3, -7, 4])[::-1])
    with pytest.raises(ValueError, match="repeated"):
        features.coefficients(np.vstack([sites, sites[0]]))


def test_boundary_tensors():
    sites = np.asarray(list(itertools.product(range(9), repeat=3)))
    basis = features.coefficients(sites)

    def ix(x, y, z):
        return np.ravel_multi_index((x, y, z), (9, 9, 9))

    n, t, u = basis[ix(0, 4, 4)]
    assert n[0] > 0 and n[1] == n[2] == 0 and t[0] == 0 and t[1] == t[2] > 0
    assert not u.any()
    assert not basis[ix(4, 4, 4)].any()
    assert not basis[ix(1, 4, 4), :2].any() and basis[ix(1, 4, 4), 2, 0] > 0


def test_preflight_refuses_low_memory(monkeypatch, prism):
    monkeypatch.setattr(predict, "memory_budget", lambda: 10**6)
    with pytest.raises(MemoryError):
        predict.memory_check(prism)
    with pytest.raises(MemoryError):
        predict.solver_check(prism.case)


@pytest.mark.native
@pytest.mark.slow
def test_archived_voxels_and_fft_grid_match_adda(tmp_path):
    """Match every coordinate in order, even on the large export-only cases."""
    import csv
    import json
    import os
    import subprocess
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from npw.case import ROOT
    from npw.geometry import adda_fft_grid
    from npw.native import invocation
    from tools.verify_results import cases
    from training.records import particles

    panel = particles(1) + particles(2)
    with (ROOT / "training/selection.csv").open(newline="", encoding="utf-8") as file:
        for r in csv.DictReader(file):
            panel.append(
                Case(
                    r["shape"],
                    json.loads(r["params"]),
                    int(r["grid"]),
                    float(r["n"]),
                    float(r["dpl"]),
                )
            )
    for file in sorted((ROOT / "results").glob("*.json")):
        panel.extend(cases(file.stem).values())
    shapes = {(c.shape, c.params, c.grid): c for c in panel}
    assert len(shapes) == 457 and max(c.grid for c in shapes.values()) == 128
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ADDA_", "NPW_"))}
    for key, c in shapes.items():
        expected, box = adda_positions(*key)
        args, extra = invocation(c, kernel(c), fixed=True)
        with TemporaryDirectory(dir=tmp_path) as folder:
            result = subprocess.run(
                [*args, "-prognosis", "-save_geom", "mesh.dat"],
                cwd=folder,
                env=env | extra,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert result.returncode == 0, (key, result.stdout, result.stderr)
            mesh = Path(folder) / "out/mesh.dat"
            actual = np.loadtxt(mesh, dtype=np.int64, ndmin=2)
            np.testing.assert_array_equal(actual, expected, err_msg=c.key)
            log = (Path(folder) / "out/log").read_text()
            fft = "x".join(map(str, adda_fft_grid(box)))
            assert f"The FFT grid is: {fft}\n" in log, c.key
    print(f"Native ADDA matched every site and FFT grid for {len(shapes)} input geometries.")
