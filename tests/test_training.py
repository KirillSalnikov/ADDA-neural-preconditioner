import json

import numpy as np
import pytest
import torch

from training.design import boundary_point, perturbations, rectangle, split
from training.fit import objective, replay
from training.probe import measure
from training.records import SEEDS, particles, responses


def test_record_count_and_residuals():
    solves = 0
    for stage in SEEDS:
        assert len(particles(stage)) == 192
        counts, errors, origin = responses(stage)
        assert np.isfinite(origin).all()
        assert 0 < counts.min() <= counts.max() < 15000 and errors.max() <= 1.0e-5
        solves += counts.shape[0] * counts.shape[1]
    assert solves == 9984
    assert objective(100, 100) == 0 and objective(80, 100) < 0 < 0.2 < objective(120, 100)


def test_four_corner_signal():
    pts = perturbations(7501, 10, np.zeros(24), 6)
    u = pts[:, :12]
    v = pts[:, 12:]
    y = u[:, 0] - 2 * v[:, 1] + u[:, 3] * v[:, 2] + 0.3 * u[:, 4] ** 2
    directions, odd, even, mixed = rectangle(pts, y)
    a, b = directions.transpose(1, 0, 2)
    np.testing.assert_allclose(odd, np.c_[a[:, 0], -2 * b[:, 1]], atol=1.0e-14)
    np.testing.assert_allclose(even, 0.3 * a[:, 4] ** 2, atol=1.0e-14)
    np.testing.assert_allclose(mixed, a[:, 3] * b[:, 2], atol=1.0e-14)
    with pytest.raises(ValueError):
        rectangle(pts[:-1], y[:-1])
    pts[2, 0] += 0.2
    with pytest.raises(ValueError):
        rectangle(pts, y)


def test_constrained_boundary_gradient():
    torch.manual_seed(341)
    g = torch.randn(3, 12, dtype=torch.float64, requires_grad=True)
    e = torch.linspace(0.1, 2.0, 12, dtype=torch.float64).repeat(3, 1)
    Q = torch.eye(12, dtype=torch.float64).repeat(3, 1, 1)
    v = boundary_point(g, Q, e, 1.3)
    torch.testing.assert_close(v.norm(dim=1), g.new_full((3,), 1.3))
    assert torch.autograd.gradcheck(lambda z: boundary_point(z, Q, e, 1.3), (g,), fast_mode=True)


def test_mask_folds_keep_replicates_together():
    from types import SimpleNamespace

    rng = np.random.default_rng(907)
    batch = [SimpleNamespace(mask=i % 9) for i in rng.permutation(18)]
    visits = []
    for train, test in split(batch):
        x = {s.mask for s in train}
        y = {s.mask for s in test}
        assert x.isdisjoint(y)
        visits.extend(y)
    assert sorted(visits) == list(range(9))


@pytest.mark.slow
def test_final_two_updates_reproduce_parameters(tmp_path):
    a, diff = replay(tmp_path / "fit")
    assert [r["settings"]["cols"] for r in a] == [16, 24]
    assert max(diff.values()) <= 1.0e-7
    assert a[0]["history"][-1]["step"] == a[1]["history"][-1]["step"] == 250
    record = json.loads((tmp_path / "fit/replay.json").read_text())
    assert record["absolute_error"] == diff


@pytest.mark.slow
@pytest.mark.native
def test_actual_training_probe(tmp_path):
    report = measure(tmp_path / "probe", 1, 98)
    assert len(report["measurements"]) == 26
    assert report["max_count_difference"] <= 1
