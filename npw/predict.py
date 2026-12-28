"""Memory-aware CPU inference and byte-compatible export of local ADDA blocks."""

import ctypes as ct
import hashlib
import json
import math
import os
import struct
import tempfile
import weakref
from pathlib import Path

import numpy as np

from .case import ROOT, WEIGHTS
from .geometry import adda_box, adda_fft_grid, adda_positions

HERE = Path(__file__).resolve().parent
BUILD = ROOT / "build"
ENTRY = np.dtype([("ptr", "=u8"), ("step", "=i4", 3), ("sign", "=i4")], align=True)
HEADER = struct.Struct("<8s8Q4d24x")
RECORD = np.dtype([("coord", "<u4", 3), ("check", "<u4"), ("val", "<c16", 15)], align=False)
if ENTRY.itemsize != 24 or HEADER.size != 128 or RECORD.itemsize != 256 or not np.little_endian:
    raise RuntimeError("incorrect host ABI for NPWBLK01")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def memory_budget():
    """Keep spare memory for ADDA, the desktop and any concurrent work."""
    host = Path("/proc/meminfo").read_text().splitlines()
    available = next(int(q.split()[1]) * 1024 for q in host if q.startswith("MemAvailable:"))
    bounds = [available, 60 * 2**30]
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            directory = root / line[3:].lstrip("/")
            while directory.is_relative_to(root):
                file = directory / "memory.max"
                if file.exists() and file.read_text().strip() != "max":
                    bounds.append(
                        int(file.read_text()) - int((directory / "memory.current").read_text())
                    )
                if directory == root:
                    break
                directory = directory.parent
    available = min(bounds)
    return max(0, available - min(6 * 2**30, max(256 * 2**20, available // 6)))


def solver_check(c):
    """Conservative workspace check before allocating geometry or starting native ADDA."""
    box = adda_box(c.shape, c.params, c.grid)
    # Bound FFT and local three-vector storage before counting occupied sites.
    estimate = 128 * 2**20 + 240 * math.prod(adda_fft_grid(box)) + 2048 * math.prod(box)
    if estimate > memory_budget():
        raise MemoryError(f"ADDA workspace {estimate / 2**30:.1f} GiB exceeds available budget")
    return estimate


def memory_check(p):
    from . import features as op

    group = op.kernel_subgroup([{"R": m} for m, _ in op.signed_permutations()], p.fft_grid)
    batch = 1 if p.case.grid >= 64 else (2 if p.case.grid >= 36 else 8)
    voxels = math.prod((int(x) + 3) // 4 * 4 for x in p.box)
    estimate = 512 * 2**20 + voxels * (160 * len(group) + 1152 * batch) + 2600 * p.n
    if estimate > memory_budget():
        raise MemoryError(f"CPU workspace {estimate / 2**30:.1f} GiB exceeds available budget")
    return estimate


class Particle:
    def __init__(self, c, rule):
        if c.ranks != 1:
            raise ValueError("this CPU path is sequential")
        self.rule = tuple(rule)
        self.case = c
        self.kd, self.m, self.dpl = c.kd, complex(c.n), c.dpl
        self.positions, self.box = adda_positions(c.shape, c.params, c.grid)
        self.fft_grid = adda_fft_grid(self.box, 1)
        self.n = len(self.positions)
        self.ka = self.kd * (3 * self.n / (4 * math.pi)) ** (1 / 3)
        if self.n <= 0 or math.prod(self.box) >= 2**31:
            raise ValueError("empty or oversized lattice")


def volumes(p):
    from scipy.ndimage import distance_transform_cdt

    from . import features as op

    pos = np.asarray(p.positions, dtype=np.int64)
    rel = pos - pos.min(0)
    shape = tuple(map(int, rel.max(0) + 1))
    occ = np.zeros(shape, np.uint8)
    xyz = tuple(rel.T)
    occ[xyz] = 1
    depth = distance_transform_cdt(np.pad(occ, 1), metric="taxicab")[1:-1, 1:-1, 1:-1]
    radius = np.sqrt(np.square(rel - (np.array(shape) - 1) * 0.5).sum(axis=1))
    scale = p.m.real / p.dpl
    w, eta, b = p.rule
    materials = (
        p.m.real - 3.0,
        15.0 / p.dpl - 1.0,
        math.log(p.ka / 4),
        math.log(max(eta, 1.0e-4) / 0.05),
        float(w == "hann"),
        b,
    )
    x = np.zeros((9, *shape), dtype=np.float32)
    x[0] = occ
    x[1] = depth.astype(np.float64) * scale
    x[2][xyz] = np.minimum(radius, 28.75) * scale
    for i, value in enumerate(materials, 3):
        x[i] = occ * value
    ops, inputs, seen = [], [], {}
    sym = [{"R": mat, "name": label} for mat, label in op.signed_permutations()]
    for group in op.kernel_subgroup(sym, p.fft_grid):
        mat = group["R"]
        perm = tuple(map(int, np.abs(mat).argmax(axis=1)))
        sign = tuple(map(int, mat.sum(axis=1)))
        rev = tuple(i for i, s in enumerate(sign) if s < 0)
        turned = np.flip(occ.transpose(perm), rev)
        key = (turned.shape, np.packbits(turned).tobytes())
        if key not in seen:
            seen[key] = len(inputs)
            src = np.flip(x.transpose((0,) + tuple(i + 1 for i in perm)), tuple(i + 1 for i in rev))
            dims = (9,) + tuple(((v + 3) // 4) * 4 for v in turned.shape)
            arr = np.zeros(dims, dtype=np.float32)
            arr[:, : turned.shape[0], : turned.shape[1], : turned.shape[2]] = src
            inputs.append(arr)
        ops.append((seen[key], perm, sign, rev, turned.shape))
    depth_scaled = depth[xyz].astype(np.float32) * np.float32(scale)
    index = np.ascontiguousarray(np.ravel_multi_index(xyz, shape), np.int64)
    return inputs, ops, index, shape, np.array((1.0, *materials), np.float32), depth_scaled


def projection(api, ops, outputs, index, shape, threads):
    from . import features as op

    if (
        not ops
        or len(shape) != 3
        or min(shape) < 1
        or index.ndim != 1
        or not len(index)
        or index.dtype != np.int64
        or not index.flags.c_contiguous
        or index.min() < 0
        or index.max() >= math.prod(shape)
        or math.prod(shape) >= 2**31
    ):
        raise ValueError("invalid occupied-site indices")
    table = np.empty((31, len(ops)), dtype=ENTRY)
    for j, (u, perm, sign, rev, dims) in enumerate(ops):
        x = outputs[u]
        if (
            sorted(perm) != [0, 1, 2]
            or len(sign) != 3
            or any(s not in (-1, 1) for s in sign)
            or rev != tuple(i for i, s in enumerate(sign) if s < 0)
            or len(dims) != 3
            or x.ndim != 4
            or x.shape[0] != 31
            or x.dtype != np.float32
            or not x.flags.c_contiguous
            or any(d > x.shape[k + 1] or d != shape[perm[k]] for k, d in enumerate(dims))
        ):
            raise ValueError("bad output geometry")
        stride = [s // 4 for s in x.strides[1:]]
        if sum((d - 1) * s for d, s in zip(dims, stride)) >= 2**31:
            raise ValueError("unsupported stride")
        base = sum((dims[k] - 1) * stride[k] for k in rev)
        inv, pick, sgn = op._component_map(perm, sign, 31)
        table["ptr"][:, j] = x.ctypes.data + x.strides[0] * np.array(pick, np.uint64) + 4 * base
        table["step"][:, j, :] = [stride[k] * sign[k] for k in inv]
        table["sign"][:, j] = sgn
    y = np.empty((31, len(index)), dtype=np.float64)
    status = api.project(
        len(index),
        31,
        len(ops),
        shape[1],
        shape[2],
        index.ctypes.data,
        table.ctypes.data,
        y.ctypes.data,
        threads,
    )
    if status:
        raise RuntimeError(f"CPU projection failed {status}")
    y /= len(ops)
    return y


class TracedCPU:
    """Load locally traced graphs only after checking model and source digests."""

    def __init__(self, layout, threads):
        folder = BUILD / "traced"
        self.threads = threads
        checks = json.loads((folder / "manifest.json").read_text())
        if set(checks) != set(dependencies()) or any(
            digest(ROOT / q) != h for q, h in checks.items()
        ):
            raise RuntimeError("local traces changed, rerun make fast")
        self.so = ct.CDLL(str(BUILD / "bridge.so"))
        p, i, name = ct.c_void_p, ct.c_int, ct.c_char_p
        self.so.message.restype = name
        self.so.open_model.argtypes = [name, name, i, ct.POINTER(p)]
        self.so.close_model.argtypes = [p]
        self.so.close_model.restype = None
        self.so.predict_volume.argtypes = [p, i, i, i, i, p, p]
        self.so.apply_heads.argtypes = [p, i] + [p] * 9
        self.handle = p()
        self.checked(
            self.so.open_model(
                os.fsencode(folder / (layout + ".pt")),
                os.fsencode(folder / "heads.pt"),
                self.threads,
                ct.byref(self.handle),
            )
        )
        self.release = weakref.finalize(self, self.so.close_model, self.handle)

    def checked(self, status):
        if status:
            raise RuntimeError(self.so.message().decode("utf-8", "replace"))

    def close(self):
        self.release()

    def forward(self, data):
        n, _, x, y, z = data.shape
        raw = np.empty((n, 31, x, y, z), dtype=np.float32)
        self.checked(
            self.so.predict_volume(self.handle, n, x, y, z, data.ctypes.data, raw.ctypes.data)
        )
        return raw

    def finish(self, args):
        n = args[0].shape[1]
        result = np.empty((n, 15), dtype=np.complex128)
        gate = np.empty(n, dtype=np.float32)
        self.checked(
            self.so.apply_heads(
                self.handle, n, *(t.ctypes.data for t in args), result.ctypes.data, gate.ctypes.data
            )
        )
        return result, gate


def dependencies():
    return [
        "npw/network.py",
        "npw/predict.py",
        "npw/features.py",
        "npw/bridge.cpp",
        "build/traced/original.pt",
        "build/traced/cpu_bf16.pt",
        "build/traced/heads.pt",
        "build/bridge.so",
        "weights/model.npz",
        "weights/model.json",
    ]


def metadata():
    meta = json.loads((WEIGHTS / "model.json").read_text())
    if meta["version"] != 1 or digest(WEIGHTS / "model.npz") != meta["array_sha256"]:
        raise ValueError("model weights and configuration do not match")
    return meta


class Predictor:
    """One reusable set of parameters. Each call rebuilds all geometry and blocks."""

    def __init__(self, layout="original", fast=False, threads=3, device="cpu"):
        if layout not in ("original", "cpu_bf16") or threads < 1 or threads > 32:
            raise ValueError("invalid precision or thread count")
        if device not in ("cpu", "cuda") or (device == "cuda" and (fast or layout != "original")):
            raise ValueError("CUDA requires original precision in the PyTorch runtime")
        self.threads = threads
        self.meta = metadata()
        self.closed = False
        lib = BUILD / "project.so"
        if not lib.is_file():
            raise FileNotFoundError("missing CPU projection library, run make first")
        self.project = ct.CDLL(str(lib))
        i, p = ct.c_int, ct.c_void_p
        self.project.project.argtypes = [i, i, i, i, i, p, p, p, i]
        if fast:
            self.engine = TracedCPU(layout, threads)
        else:
            from .network import TorchEngine

            self.engine = TorchEngine(self.meta, layout, threads, device)

    def close(self):
        if not self.closed:
            self.engine.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def encode(self, p):
        """Run distinct voxel transforms and project maps to occupied sites."""
        if self.closed:
            raise RuntimeError("closed CPU model")
        memory_check(p)
        inputs, ops, index, shape, cond, depth = volumes(p)
        outputs = [None] * len(inputs)
        grouped = {}
        for j, x in enumerate(inputs):
            grouped.setdefault(x.shape[1:], []).append(j)
        max_batch = 1 if p.case.grid >= 64 else (2 if p.case.grid >= 36 else 8)
        for group in grouped.values():
            for begin in range(0, len(group), max_batch):
                ids = group[begin : begin + max_batch]
                data = np.stack([inputs[k] for k in ids])
                raw = self.engine.forward(data)
                for k, item in zip(ids, raw):
                    outputs[k] = item
        del inputs, data, raw, item
        return projection(self.project, ops, outputs, index, shape, self.threads), cond, depth

    def predict(self, p):
        from . import features as op

        y, cond, depth = self.encode(p)
        desc = op.features(p)
        seed = op.point(self.meta["base"], desc[:16])
        surface = op.point(self.meta["surface"], desc[:16]) * self.meta["alpha"]
        basis = op.coefficients(p.positions)
        params = (y, desc, seed, surface, basis, cond, depth)
        sizes = ((31, p.n), (24,), (12,), (12,), (p.n, 3, 6), (7,), (p.n,))
        args = []
        for j, (value, dims) in enumerate(zip(params, sizes, strict=True)):
            x = np.ascontiguousarray(value, dtype=np.float64 if j < 5 else np.float32)
            if x.shape != dims:
                raise ValueError("unexpected response dimensions")
            args.append(x)
        result, gate = self.engine.finish(args)
        if not np.isfinite(result).all() or not (np.all(gate >= 0.0) and np.all(gate <= 1.0)):
            raise ValueError("invalid learned tensor")
        return result, gate


def emit(path, p, values):
    path = Path(path).resolve()
    if path.exists() or values.shape != (p.n, 15) or values.dtype != np.complex128:
        raise ValueError("choose a new run file with one complex128 correction per site")
    header = HEADER.pack(
        b"NPWBLK01",
        p.n,
        *p.box,
        *p.fft_grid,
        {"tri": 0, "hann": 1}[p.rule[0]],
        p.m.real,
        p.kd,
        p.rule[1],
        p.rule[2],
    )
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".") as stream:
        stream.write(header)
        for i in range(0, p.n, 65536):
            j = min(i + 65536, p.n)
            rec = np.zeros(j - i, dtype=RECORD)
            rec["coord"] = p.positions[i:j]
            rec["val"] = values[i:j]
            if not np.isfinite(rec["val"]).all():
                raise ValueError("invalid blocks")
            rec["check"] = np.bitwise_xor.reduce(rec.view("<u4").reshape(-1, 64), axis=1)
            rec.tofile(stream)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)
    return path.stat().st_size
