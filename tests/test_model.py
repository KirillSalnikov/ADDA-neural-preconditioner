from pathlib import Path

import numpy as np
import pytest
import torch

from npw.case import Case, kernel
from npw.features import SYM
from npw.network import calibrate, load
from npw.predict import (
    HEADER,
    RECORD,
    Particle,
    Predictor,
    digest,
    emit,
    metadata,
    projection,
    volumes,
)


def test_archive_and_architecture():
    spec = metadata()
    net, head = load(spec)
    assert sum(x.numel() for x in net.parameters()) == 970382
    assert sum(x.numel() for x in head.controller.parameters()) == 3420
    assert not any(p.requires_grad for p in net.parameters())
    assert net(torch.zeros((2, 9, 8, 12, 16))).shape == (2, 31, 8, 12, 16)
    assert head.controller(torch.ones(24, dtype=torch.float64), torch.zeros(12)).shape == (12,)


def test_neutral_coefficients():
    torch.manual_seed(24)
    d = torch.randn(11, 9, dtype=torch.complex128)
    s = torch.randn(11, 6, dtype=torch.complex128)
    d1, s1, gate = calibrate(d, s, torch.zeros(11), torch.zeros(12, dtype=torch.float64))
    torch.testing.assert_close(d1, d * 0.5)
    torch.testing.assert_close(s1, s * 0.5)
    torch.testing.assert_close(gate, torch.full((11,), 0.5))


def test_reference_blocks(net, prism):
    """Fixed sample from the full training implementation, before packaging."""
    a, gate = net.predict(prism)
    with np.load(Path(__file__).with_name("reference.npz"), allow_pickle=False) as ref:
        ix = ref["index"]
        np.testing.assert_allclose(a[ix], ref["blocks"], rtol=4.0e-5, atol=2.0e-6)
        np.testing.assert_allclose(gate[ix], ref["gate"], rtol=2.0e-5, atol=2.0e-6)
    assert a.dtype == np.complex128 and a.shape == (prism.n, 15)
    assert gate.dtype == np.float32 and (gate >= 0).all() and (gate <= 1).all()


def test_projection_against_tensor_formula(net, prism):
    """Check all signs, index permutations, and complex components against R^T B R."""
    inp, ops, sites, shape, _, _ = volumes(prism)
    rng = np.random.default_rng(55173)
    maps = [rng.standard_normal((31, *x.shape[1:]), dtype=np.float32) for x in inp]
    result = projection(net.project, ops, maps, sites, shape, 2)
    ref = np.zeros_like(result)
    ij = np.array(SYM).T
    for slot, order, sign, _, dims in ops:
        R = np.eye(3)[list(order)] * np.array(sign)[:, None]
        xyz = (sites_to_xyz(sites, shape) @ R.T).astype(int)
        xyz += np.where(np.asarray(sign) < 0, np.array(dims) - 1, 0)
        raw = maps[slot][(slice(None), *xyz.T)].T
        for ri in (0, 1):
            d = raw[:, ri:18:2].reshape(-1, 3, 3)
            s = raw[:, 18 + ri : 30 : 2][:, [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
            ref[ri:18:2] += (R.T @ d @ R).reshape(-1, 9).T
            ref[18 + ri : 30 : 2] += (R.T @ s @ R)[:, ij[0], ij[1]].T
        ref[30] += raw[:, 30]
    np.testing.assert_array_equal(result, ref / len(ops))
    with pytest.raises(ValueError, match="indices"):
        projection(net.project, ops, maps, np.array([-1], np.int64), shape, 1)


def sites_to_xyz(sites, shape):
    return np.stack(np.unravel_index(sites, shape), axis=-1)


def test_export_record_layout_no_overwrite(net, prism, tmp_path):
    a, _ = net.predict(prism)
    file = tmp_path / "test.npwb"
    assert emit(file, prism, a) == 128 + 256 * prism.n
    with file.open("rb") as stream:
        head = HEADER.unpack(stream.read(128))
        records = np.fromfile(stream, dtype=RECORD)
    assert head[:9] == (b"NPWBLK01", prism.n, *prism.box, *prism.fft_grid, 1)
    np.testing.assert_array_equal(records["coord"], prism.positions)
    np.testing.assert_array_equal(records["val"], a)
    assert not np.bitwise_xor.reduce(records.view("<u4").reshape(-1, 64), axis=1).any()
    before = digest(file)
    with pytest.raises(ValueError):
        emit(file, prism, a * 0.5)
    assert digest(file) == before
    a[0, 0] = complex(float("nan"), 1)
    with pytest.raises(ValueError, match="invalid blocks"):
        emit(tmp_path / "broken.npwb", prism, a)
    assert list(tmp_path.iterdir()) == [file]


def test_bf16_changes_only_predictor(net, prism):
    a, _ = net.predict(prism)
    with Predictor(layout="cpu_bf16") as model:
        b, w = model.predict(prism)
    assert b.dtype == np.complex128 and w.dtype == np.float32
    assert np.linalg.norm(b - a) / np.linalg.norm(a) < 0.02
    with pytest.raises(RuntimeError, match="closed"):
        model.predict(prism)


@pytest.mark.slow
@pytest.mark.parametrize("layout", ["original", "cpu_bf16"])
def test_fast_backend(layout):
    c = Case("prism", (5, 0.92), 16, 2.5, 30)
    p = Particle(c, kernel(c))
    with Predictor(layout=layout) as model, Predictor(layout=layout, fast=True) as jit:
        for x, y in zip(model.predict(p), jit.predict(p), strict=True):
            np.testing.assert_array_equal(x, y)


@pytest.mark.cuda
def test_cuda_convolutions(net, prism):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    a, w = net.predict(prism)
    cudnn = torch.backends.cudnn
    owner = getattr(cudnn, "conv", cudnn)
    precision = "fp32_precision" if hasattr(owner, "fp32_precision") else "allow_tf32"
    setting = getattr(owner, precision)
    fraction = getattr(torch.cuda, "get_per_process_memory_fraction", lambda: None)
    limit = fraction()
    with Predictor(device="cuda") as gpu:
        b, w1 = gpu.predict(prism)
    assert setting == getattr(owner, precision)
    assert fraction() == limit
    np.testing.assert_allclose(a, b, rtol=1.0e-4, atol=5.0e-6)
    np.testing.assert_allclose(w, w1, rtol=1.0e-4, atol=5.0e-6)


@pytest.mark.parametrize("legacy,limit", [(True, 0.31), (False, 1.0)])
def test_cuda_context_restores_settings_even_on_error(monkeypatch, legacy, limit):
    from types import SimpleNamespace

    from npw.network import cuda_fp32

    attr, old, target = (
        ("allow_tf32", True, False) if legacy else ("fp32_precision", "tf32", "ieee")
    )
    owner = SimpleNamespace(**{attr: old})
    backend = owner if legacy else SimpleNamespace(conv=owner)
    monkeypatch.setattr(torch.backends, "cudnn", backend)
    changes = []
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda: limit, raising=False)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", changes.append)
    with pytest.raises(RuntimeError, match="synthetic failure"), cuda_fp32():
        assert getattr(owner, attr) == target
        raise RuntimeError("synthetic failure")
    assert getattr(owner, attr) == old
    assert changes == ([0.5, limit] if limit > 0.5 else [])


def test_cuda_preflight_declines_before_copying_data(monkeypatch):
    from npw.network import TorchEngine

    device = object.__new__(TorchEngine)
    device.device = "cuda"
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1 << 20, 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    with pytest.raises(MemoryError, match="CUDA headroom"):
        device.forward(np.zeros((1, 9, 16, 16, 16), dtype=np.float32))


@pytest.mark.slow
def test_rebuild_traces_and_detect_stale_source(tmp_path, monkeypatch):
    from shutil import copyfile

    from npw import network, predict

    for rel in predict.dependencies():
        if rel.endswith(".pt"):
            continue
        target = tmp_path / rel
        target.parent.mkdir(exist_ok=True, parents=True)
        copyfile(predict.ROOT / rel, target)
    for module in (network, predict):
        monkeypatch.setattr(module, "ROOT", tmp_path)
        monkeypatch.setattr(module, "BUILD", tmp_path / "build")
    with torch.random.fork_rng(devices=[]):
        network.compile_cpu()
    assert (tmp_path / "build/traced/manifest.json").is_file()
    (tmp_path / "npw/features.py").write_text("changed")
    with pytest.raises(RuntimeError, match="traces changed"):
        predict.TracedCPU("original", 3)


def test_loader_refuses_incomplete_or_wrong_dtype_arrays(tmp_path, monkeypatch):
    from npw import network

    meta = metadata()
    with np.load(network.WEIGHTS / "model.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    monkeypatch.setattr(network, "WEIGHTS", tmp_path)
    name = next(iter(arrays))
    arrays[name] = arrays[name].astype(np.int32)
    np.savez(tmp_path / "model.npz", **arrays)
    with pytest.raises(ValueError, match="invalid model parameter"):
        load(meta)
    del arrays[name]
    np.savez(tmp_path / "model.npz", **arrays)
    with pytest.raises(ValueError, match="unexpected model parameters"):
        load(meta)
