"""Reproduce the two selected ADDA-guided updates with the U-Net frozen."""

import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch

from npw.case import WEIGHTS, kernel
from npw.features import features, point
from npw.native import write_json
from npw.network import Conditioner
from npw.predict import Particle, metadata
from tools.verify_results import cases, mask_id, require, selection

from .design import (
    OPTIONS,
    Batch,
    boundary_point,
    cross_validate,
    curvature,
    gradients,
    perturbations,
    psd,
    rectangle,
)
from .records import HERE, SEEDS, particles, responses

# Selected on development geometries. Both stages train for 250 AdamW steps.
SCHEDULE = {
    1: {"reg": 0.019, "max_shift": 0.88, "only": "both"},
    2: {"reg": 0.008, "max_shift": 1.22, "only": "surface"},
}


def objective(it, baseline):
    """Log work relative to the calibrated analytical solve, with a slowdown penalty."""
    z = float(np.clip(math.log(it / baseline), -0.95, 0.75))
    return z + 0.35 * max(z, 0.0)


def examples(stage):
    counts, _, origin = responses(stage)
    work = counts.sum(axis=2)
    reserved = {
        mask_id(c) for name in ("main", "high", "large", "transfer") for c in cases(name).values()
    }
    reserved.update(selection()[0])
    seen = set()
    rows = []
    for i, c in enumerate(particles(stage)):
        key = mask_id(c)
        require(key not in seen and key not in reserved, f"duplicated or held-out lattice {c.key}")
        seen.add(key)
        x = features(Particle(c, kernel(c)))
        pts = perturbations(SEEDS[stage], i, origin[i], 6)
        costs = [objective(n, work[i, 0]) for n in work[i, 1:]]
        rows.append(Batch(key, x, origin[i], *rectangle(pts, costs)))
    return rows


def tensor(values):
    return torch.as_tensor(np.asarray(values), dtype=torch.float64)


def start():
    spec = metadata()
    net = Conditioner(spec["width"], spec["radius"])
    interface = copy.deepcopy(spec["surface"])
    with np.load(HERE / "start.npz", allow_pickle=False) as file:
        net.load_state_dict({k: tensor(file[k]) for k in net.state_dict()}, strict=True)
        interface["coef"] = file["surface"].tolist()
    return net, interface


def optimize(rows, net, interface, beta, H, reg, max_shift, only, steps=250):
    """Take a bounded model step. Differentiate the active trust-region constraint."""
    spec = metadata()
    net.requires_grad_(only == "both").train()
    x = tensor([r.x for r in rows])
    matrix0 = tensor([point(spec["base"], q.x[:16]) for q in rows])
    origin = tensor([q.anchor for q in rows])
    boundary0 = tensor(interface["coef"]).clone()
    increment = torch.nn.Parameter(torch.zeros_like(boundary0))
    V = tensor([interface["blocks"][int(q.x[1] >= 0.0)]["vectors"] for q in rows])
    eig = tensor([interface["blocks"][int(q.x[1] >= 0.0)]["value"] for q in rows])
    z = x[:, :16]
    g = x[:, : beta.shape[1]] @ tensor(beta).T
    h = tensor(H)

    def forward():
        policy = boundary0 + 0.005 * increment
        m = net(x, matrix0)
        b = spec["alpha"] * boundary_point(z @ policy.T, V, eig, interface["radius"])
        return torch.cat([m, b], dim=1), policy

    pred, _ = forward()
    require(
        (pred.detach() - origin).abs().max() <= 1.0e-6, "optimization starts from a different model"
    )
    groups = []
    if only == "both":
        groups.append(dict(params=list(net.parameters()), factor=0.0023))
    groups.append(dict(params=[increment], factor=0.019))
    optimizer = torch.optim.AdamW(groups, weight_decay=0.003)
    history = []
    for i in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = group["factor"] * (0.04 + 0.48 * (1.0 + math.cos(math.pi * i / steps)))
        pred, _ = forward()
        delta = pred - origin
        length = delta.norm(dim=1)
        local = (delta * (g + 0.5 * (delta @ h))).sum(1)
        loss = (
            local + 0.5 * reg * length.square() + 0.15 * torch.relu(length - max_shift).square()
        ).mean()
        loss = loss + 0.00028 * increment.square().sum()
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite trust loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [*net.parameters(), increment], 0.20, error_if_nonfinite=True
        )
        optimizer.step()
        if i % 25 == 0 or i + 1 == steps:
            history.append(
                dict(
                    step=i + 1,
                    loss=float(loss.detach()),
                    estimated=float(local.detach().mean()),
                    rms=float(length.detach().square().mean().sqrt()),
                    max=float(length.detach().max()),
                )
            )
    with torch.no_grad():
        final, coef = forward()
        interface["coef"] = coef.tolist()
        exact = np.stack([point(interface, q.x[:16]) * spec["alpha"] for q in rows])
        diff = np.max(abs(exact - final[:, 12:].numpy()))
        require(
            diff <= 8.0e-7 and torch.isfinite(final).all(),
            "different projection in training and inference",
        )
        length = (final - origin).norm(dim=1)
        require(length.max() <= max_shift + 0.5, "update exceeded the trust region")
    return history


def train(stage, net, interface):
    rows = examples(stage)
    cv, mixed = cross_validate(rows, OPTIONS)
    coupling = (
        float(np.clip(2 * mixed["correlation"], 0.0, 0.85)) if mixed["alignment"] > 0 else 0.0
    )
    spec = cv[0]["settings"]
    h = psd(curvature(rows), coupling)
    beta = gradients(rows, **spec)
    log = optimize(rows, net, interface, beta, h, **SCHEDULE[stage])
    return dict(
        round=stage,
        particles=len(rows),
        solves=len(rows) * 26,
        settings=spec,
        coupling=coupling,
        validation=cv[0]["combined"],
        schedule=SCHEDULE[stage],
        history=log,
    )


def differences(net, interface):
    """Compare only after training. The released head is never an optimisation target."""
    with np.load(WEIGHTS / "model.npz", allow_pickle=False) as archive:
        delta = {
            k: float(np.max(abs(v.numpy() - archive["controller." + k])))
            for k, v in net.state_dict().items()
        }
    reference = metadata()["surface"]["coef"]
    delta["surface"] = float(np.max(abs(np.asarray(interface["coef"]) - reference)))
    return delta


def replay(out=None):
    torch.set_num_threads(1)
    net, interface = start()
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
    report = []
    for stage in SCHEDULE:
        result = train(stage, net, interface)
        report.append(result)
        print(
            f"Round {stage}   {result['solves']} solves   "
            f"features {result['settings']['cols']}   coupling {result['coupling']:.6f}",
            flush=True,
        )
        if out is not None:
            params = {k: v.numpy() for k, v in net.state_dict().items()}
            np.savez_compressed(
                out / f"round_{stage}.npz", **params, surface=np.asarray(interface["coef"])
            )
    diff = differences(net, interface)
    worst = max(diff.values())
    if out is not None:
        write_json(out / "replay.json", dict(stages=report, absolute_error=diff))
    print(f"Maximum absolute parameter difference {worst:.6g}")
    require(worst <= 1.0e-7, "controller differs from the release, check input arrays and BLAS")
    return report, diff


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        help="optional new directory for the two small sets of learned coefficients",
    )
    replay(p.parse_args().out)
