"""The single released architecture, split at the signed-axis projection.

The U-Net runs once per distinct transformed occupancy. After projection,
the conditioner sees one vector per particle, not one vector per dipole.
The heads return 15 complex entries per occupied site. ADDA reuses them
for all iterations and both incident polarizations.
"""

from contextlib import contextmanager, nullcontext

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .case import ROOT, WEIGHTS
from .predict import BUILD, dependencies, digest, metadata

D_DIAG = (0, 4, 8)
S_DIAG = (0, 1, 2)
SYMMETRIC = (0, 3, 4, 3, 1, 5, 4, 5, 2)
GAINS = (0.27, 0.23, 0.22, 0.21, 0.28, 0.22, 0.23, 0.21, 0.047, 0.046, 0.64, 0.34)
BOUNDARY = (0.095, 0.095, 0.095, 0.095, 0.090, 0.090, 0.135, 0.135, 0.135, 0.135, 0.12, 0.12)


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, padding=1)
        self.c2 = nn.Conv3d(cout, cout, 3, padding=1)

    def forward(self, x):
        return F.gelu(self.c2(F.gelu(self.c1(x))))


class GatedUNet(nn.Module):
    """Three geometry channels plus six material/NPW channels. Two skip connections."""

    def __init__(self, base=24):
        super().__init__()
        self.e0 = Block(3, base)
        self.d0 = nn.Conv3d(base, 2 * base, 2, stride=2)
        self.e1 = Block(2 * base, 2 * base)
        self.d1 = nn.Conv3d(2 * base, 4 * base, 2, stride=2)
        self.mid = Block(4 * base, 4 * base)
        self.u1 = nn.ConvTranspose3d(4 * base, 2 * base, 2, stride=2)
        self.x1 = Block(4 * base, 2 * base)
        self.u0 = nn.ConvTranspose3d(2 * base, base, 2, stride=2)
        self.x0 = Block(2 * base, base)
        self.out = nn.Conv3d(base, 30, 1)
        self.condition = nn.Conv3d(6, base, 3, padding=1, bias=False)
        self.spatial = nn.Conv3d(base, 1, 1, bias=False)
        self.prior = nn.Parameter(torch.zeros(8))

    def levels(self, initial):
        h0 = F.gelu(self.e0.c2(F.gelu(initial)))
        h1 = self.e1(self.d0(h0))
        h2 = self.mid(self.d1(h1))
        h = self.x1(torch.cat([self.u1(h2), h1], dim=1))
        return self.x0(torch.cat([self.u0(h), h0], dim=1))

    def forward(self, x):
        initial = self.e0.c1(x[:, :3].contiguous()) + self.condition(x[:, 3:].contiguous())
        features = self.levels(initial)
        return torch.cat((self.out(features), self.spatial(features)), dim=1)


class PackedCPU(nn.Module):
    """Optional CPU BF16 convolution. Merge the two input and output convolutions."""

    def __init__(self, net):
        super().__init__()
        fmt = torch.channels_last_3d
        first = torch.cat((net.e0.c1.weight, net.condition.weight), dim=1)
        final = torch.cat((net.out.weight, net.spatial.weight), dim=0)
        self.register_buffer("first", first.contiguous(memory_format=fmt))
        self.register_buffer("final", final.contiguous(memory_format=fmt))
        self.register_buffer("bias", torch.cat((net.out.bias, net.out.bias.new_zeros(1))))
        self.base = net.to(memory_format=fmt)

    def forward(self, x):
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            first = F.conv3d(
                x.contiguous(memory_format=torch.channels_last_3d),
                self.first,
                self.base.e0.c1.bias,
                padding=1,
            )
            raw = F.conv3d(self.base.levels(first), self.final, self.bias)
        return raw.float()


class Conditioner(nn.Module):
    """Predict 12 real coefficients from 24 shape and material descriptors."""

    def __init__(self, width=40, radius=4.0):
        super().__init__()
        self.radius = float(radius)
        self.skip = nn.Linear(24, 12, bias=False, dtype=torch.float64)
        self.net = nn.Sequential(
            nn.Linear(24, width, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(width, width, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(width, 12, dtype=torch.float64),
        )

    def forward(self, x, seed):
        # The same projection and precision are used during the final fit.
        u = torch.clamp(seed + (0.72 * self.skip(x) + self.net(x)), min=-2.4, max=2.4)
        return u * torch.clamp(
            self.radius / u.norm(dim=-1, keepdim=True).clamp_min(1.0e-12), max=1.0
        )


def calibrate(d, s, logits, point):
    """Independently scale scalar and trace-free parts in magnitude and phase."""
    u = point * point.new_tensor(GAINS)
    gains = torch.exp(torch.complex(u[:8:2], u[1:8:2]))
    bias = torch.complex(u[8], u[9])
    w = torch.sigmoid(logits * u[11].exp().float() + u[10].float())

    def scale(x, diag, iso, dev, extra):
        alpha = x[:, diag].mean(-1, keepdim=True) * (iso - dev) + extra
        y = x + (dev - 1.0) * x
        y[:, diag] = y[:, diag] + alpha
        return y * w[:, None]

    return scale(d, D_DIAG, gains[0], gains[1], 0.0), scale(s, S_DIAG, gains[2], gains[3], bias), w


def add_boundary(d, s, w, basis, point):
    """Add normal, tangential and near-surface contributions to D and S."""
    theta = (point * point.new_tensor(BOUNDARY)).reshape(2, 3, 2)
    coeff = basis.transpose(1, 2) @ theta.permute(1, 0, 2).reshape(3, 4)
    dd = torch.complex(coeff[:, :, 0], coeff[:, :, 1])
    ds = torch.complex(coeff[:, :, 2], coeff[:, :, 3])
    return d + w[:, None] * dd[:, SYMMETRIC], s + w[:, None] * ds, w


class Heads(nn.Module):
    def __init__(self, prior, controller):
        super().__init__()
        self.register_buffer("prior", prior)
        self.controller = controller

    def fields(self, projected, cond, depth):
        """Frozen tensor maps and uncalibrated logits, shared by solver probes."""
        values = projected.T
        v = torch.complex(values[:, :30:2], values[:, 1:30:2])
        logits = (
            self.prior[:7] @ cond
            + values[:, 30].float()
            + self.prior[7] * F.softplus((depth - 1.50) * 6.0)
        )
        return v[:, :9], v[:, 9:], logits

    def forward(self, projected, descriptor, seed, boundary, basis, cond, depth):
        point = self.controller(descriptor, seed)
        d, s, w = calibrate(*self.fields(projected, cond, depth), point)
        d, s, w = add_boundary(d, s, w, basis, boundary)
        return torch.cat((d, s), dim=1), w


def load(meta, layout="original"):
    """Read plain numerical arrays. No Python objects are deserialized."""
    net = GatedUNet(meta["channels"])
    controller = Conditioner(meta["width"], meta["radius"])
    modules = {"backbone": net, "controller": controller}
    with np.load(WEIGHTS / "model.npz", allow_pickle=False) as archive:
        expected = {f"{k}.{name}" for k, m in modules.items() for name in m.state_dict()}
        if set(archive.files) != expected:
            raise ValueError("unexpected model parameters")
        for key, module in modules.items():
            state = {}
            for name, reference in module.state_dict().items():
                array = archive[f"{key}.{name}"]
                value = torch.from_numpy(array)
                if (
                    value.dtype != reference.dtype
                    or value.shape != reference.shape
                    or not np.isfinite(array).all()
                ):
                    raise ValueError(f"invalid model parameter {name}")
                state[name] = value
            module.load_state_dict(state, strict=True)
            module.eval().requires_grad_(False)
    # The CPU head keeps its own prior, even when the CNN is moved to CUDA.
    head = Heads(net.prior.detach().clone(), controller).eval().requires_grad_(False)
    if layout == "cpu_bf16":
        net = PackedCPU(net).eval().requires_grad_(False)
    elif layout != "original":
        raise ValueError("unknown CPU layout")
    return net, head


@contextmanager
def cuda_fp32():
    """Keep the caller's stricter memory cap and restore its convolution precision."""
    cuda = torch.cuda
    cudnn = torch.backends.cudnn
    if hasattr(cudnn, "conv") and hasattr(cudnn.conv, "fp32_precision"):
        owner, name, value = cudnn.conv, "fp32_precision", "ieee"
    else:  # Older PyTorch releases expose a single cuDNN TF32 switch.
        owner, name, value = cudnn, "allow_tf32", False
    previous = getattr(owner, name)
    fraction = getattr(cuda, "get_per_process_memory_fraction", lambda: None)()
    limited = fraction is not None and fraction > 0.5
    if limited:
        cuda.set_per_process_memory_fraction(0.5)
    try:
        setattr(owner, name, value)
        yield
    finally:
        setattr(owner, name, previous)
        if limited:
            cuda.set_per_process_memory_fraction(fraction)


class TorchEngine:
    def __init__(self, meta, layout, threads, device):
        torch.set_num_threads(threads)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable, choose CPU inference")
        self.device = device
        self.net, self.head = load(meta, layout)
        with cuda_fp32() if device == "cuda" else nullcontext():
            self.net.to(device)

    @torch.no_grad()
    def forward(self, data):
        if self.device == "cuda":
            free, total = torch.cuda.mem_get_info()
            cached = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
            budget = min(total // 2, free + cached - min(2 * 2**30, total // 5))
            needed = 512 * 2**20 + data.size // 9 * 1500
            if needed > budget:
                raise MemoryError("insufficient CUDA headroom for this volume, use --device cpu")
        with cuda_fp32() if self.device == "cuda" else nullcontext():
            x = torch.from_numpy(data).to(self.device)
            return self.net(x).contiguous().cpu().numpy()

    @torch.no_grad()
    def finish(self, args):
        values, gate = self.head(*(torch.from_numpy(a) for a in args))
        return values.numpy(), gate.numpy()

    def close(self):
        self.net = self.head = None


@torch.no_grad()
def compile_cpu():
    """Build local TorchScript caches for the optional low-startup CLI."""
    import json

    from .predict import TracedCPU

    torch.set_num_threads(3)
    folder = BUILD / "traced"
    folder.mkdir(exist_ok=True, parents=True)
    spec = metadata()
    torch.manual_seed(209312)
    inp = torch.randn(1, 9, 16, 16, 16)
    n = 111
    last = tuple(
        torch.randn(*shape, dtype=torch.float64)
        for shape in ((31, n), (24,), (12,), (12,), (n, 3, 6))
    ) + (torch.randn(7), torch.randn(n))
    original, heads = load(spec)
    packed, _ = load(spec, "cpu_bf16")
    for label, model, inputs in (
        ("original", original, (inp,)),
        ("cpu_bf16", packed, (inp,)),
        ("heads", heads, last),
    ):
        module = torch.jit.trace(model, inputs, check_trace=False, strict=True)
        module.save(str(folder / (label + ".pt")))
    manifest = {rel: digest(ROOT / rel) for rel in dependencies()}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for layout, ref in (("original", original), ("cpu_bf16", packed)):
        engine = TracedCPU(layout, 3)
        try:
            test = torch.randn(2, 9, 12, 16, 20)
            raw = engine.forward(test.numpy())
            if not np.array_equal(ref(test).numpy(), raw):
                raise ValueError("compiled convolutions differ")
            args = [v.numpy() for v in last]
            actual = engine.finish(args)
            if not all(
                np.array_equal(a, b.numpy()) for a, b in zip(actual, heads(*last), strict=True)
            ):
                raise ValueError("compiled heads differ")
        finally:
            engine.close()
    print("Both CPU precision modes passed the trace check.")


if __name__ == "__main__":
    compile_cpu()
